"""Audio input sources (Strategy pattern).

Every source yields chunks that follow the Bipin audio contract:
``np.ndarray``, ``dtype=float32``, mono, 16 000 Hz, values in ``[-1, 1]``.

Sources
-------
* :class:`DeviceInputSource`   - any input device (microphone, VB-Cable "CABLE Output").
* :class:`WasapiLoopbackSource` - Windows speaker loopback via PyAudioWPatch.
* :class:`FileSimulatorSource` - plays a ``.wav`` / ``.mp3`` file as if it were a live stream.

Optional dependencies are imported inside the classes, so a missing package only
disables that one source. Use :meth:`AudioSource.check` to get a calm status message
for the UI instead of an exception.
"""

from __future__ import annotations

import io
import queue
import shutil
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import Iterator, Optional, Union

import numpy as np

from core import SAMPLE_RATE

DEFAULT_CHUNK_SECONDS: float = 0.5


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SourceStatus:
    """Availability of a source, shown in the UI as a status line."""

    ready: bool
    message: str


def to_mono_16k(data: np.ndarray, sample_rate: int) -> np.ndarray:
    """Convert any PCM array to the Bipin contract (float32, mono, 16 kHz).

    Args:
        data: Array shaped ``(n,)`` or ``(n, channels)``; int16/int32/float input.
        sample_rate: Sample rate of ``data`` in Hz.

    Returns:
        Contiguous ``float32`` mono array at 16 000 Hz, clipped to ``[-1, 1]``.
    """
    arr = np.asarray(data)
    if arr.dtype == np.int16:
        arr = arr.astype(np.float32) / 32768.0
    elif arr.dtype == np.int32:
        arr = arr.astype(np.float32) / 2147483648.0
    elif arr.dtype == np.uint8:
        arr = (arr.astype(np.float32) - 128.0) / 128.0
    else:
        arr = arr.astype(np.float32, copy=False)

    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    elif arr.ndim != 1:
        raise ValueError(f"Unsupported audio shape {arr.shape}")

    if sample_rate != SAMPLE_RATE and arr.size:
        from scipy.signal import resample_poly

        g = gcd(int(sample_rate), SAMPLE_RATE)
        arr = resample_poly(arr, SAMPLE_RATE // g, int(sample_rate) // g).astype(np.float32)

    return np.ascontiguousarray(np.clip(arr, -1.0, 1.0), dtype=np.float32)


class StreamResampler:
    """Chunk-by-chunk resampler to 16 kHz that keeps state between chunks.

    An anti-alias low-pass (8th-order Butterworth at 7.2 kHz, ``sosfilt`` with
    carried state) followed by linear interpolation with a carried fractional
    position. Feeding a signal in pieces gives the same samples as feeding it whole,
    so there are no clicks at chunk edges.

    Args:
        src_rate: Input sample rate in Hz.
        dst_rate: Output sample rate in Hz.
    """

    def __init__(self, src_rate: int, dst_rate: int = SAMPLE_RATE) -> None:
        from scipy.signal import butter

        self.src_rate, self.dst_rate = int(src_rate), int(dst_rate)
        self.step = self.src_rate / self.dst_rate
        cutoff = min(0.45 * self.dst_rate, 0.45 * self.src_rate)
        self._sos = butter(8, cutoff / (self.src_rate / 2), btype="low", output="sos")
        self._zi = np.zeros((self._sos.shape[0], 2))
        self._prev = 0.0     # last filtered sample of the previous chunk
        self._t = 1.0        # next output position, in samples of [prev, chunk...]

    def process(self, x: np.ndarray) -> np.ndarray:
        """Resample one chunk; returns float32 at ``dst_rate``."""
        from scipy.signal import sosfilt

        if x.size == 0:
            return np.zeros(0, dtype=np.float32)
        y, self._zi = sosfilt(self._sos, np.asarray(x, dtype=np.float64), zi=self._zi)
        buf = np.concatenate(([self._prev], y))
        last = buf.size - 1
        if self._t > last:
            n = 0
        else:
            n = int(np.floor((last - self._t) / self.step)) + 1
        pos = self._t + np.arange(n) * self.step
        out = np.interp(pos, np.arange(buf.size), buf)
        self._t = self._t + n * self.step - last
        self._prev = float(buf[-1])
        return out.astype(np.float32)


def ffmpeg_available() -> bool:
    """Return True when an ``ffmpeg`` executable is on PATH."""
    return shutil.which("ffmpeg") is not None


def load_audio_file(source: Union[str, Path, bytes, io.BytesIO], filename: str = "") -> np.ndarray:
    """Decode a ``.wav`` or ``.mp3`` file (or a video's audio track) into the Bipin contract.

    ``.wav`` (and other libsndfile formats) are decoded natively with ``soundfile``.
    ``.mp3`` is tried with ``soundfile`` first (libsndfile >= 1.1), then ``ffmpeg``.

    Args:
        source: File path, raw bytes, or a binary buffer (e.g. a Streamlit upload).
        filename: Original name, used to guess the format for byte input.

    Returns:
        float32 mono 16 kHz array.

    Raises:
        RuntimeError: When the file cannot be decoded; the message is UI-safe.
    """
    import soundfile as sf

    if isinstance(source, (str, Path)):
        path = Path(source)
        raw = path.read_bytes()
        filename = filename or path.name
    elif isinstance(source, io.BytesIO):
        raw = source.getvalue()
    else:
        raw = bytes(source)

    try:
        data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        return to_mono_16k(data, sr)
    except Exception as native_err:  # noqa: BLE001 - fall through to ffmpeg
        if not ffmpeg_available():
            ext = Path(filename).suffix.lower() or "file"
            raise RuntimeError(
                f"Could not decode this {ext}. Install ffmpeg to open .mp3 files, "
                f"or upload a .wav file. ({native_err})"
            ) from native_err

    # Decode from a temp file, not stdin: video containers (.mp4, .mov) need seeking.
    import os
    import tempfile

    fd, tmp = tempfile.mkstemp(suffix=Path(filename).suffix or ".bin")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", tmp, "-vn",
            "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "pipe:1",
        ]
        proc = subprocess.run(cmd, capture_output=True, check=False)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    if proc.returncode != 0 or not proc.stdout:
        msg = proc.stderr.decode("utf-8", "ignore").strip() or "unknown ffmpeg error"
        raise RuntimeError(f"ffmpeg could not decode the file: {msg}")
    return np.clip(np.frombuffer(proc.stdout, dtype=np.float32), -1.0, 1.0).copy()


# --------------------------------------------------------------------------- #
# Strategy base
# --------------------------------------------------------------------------- #
class AudioSource(ABC):
    """Common interface for every audio input.

    Usage::

        with source:                      # start() / stop()
            for chunk in source.stream():
                ...

    Attributes:
        name: Human-readable label for the UI.
        chunk_seconds: Duration of each yielded chunk.
    """

    name: str = "Audio source"

    def __init__(self, chunk_seconds: float = DEFAULT_CHUNK_SECONDS) -> None:
        if chunk_seconds <= 0:
            raise ValueError("chunk_seconds must be > 0")
        self.chunk_seconds = float(chunk_seconds)
        self._running = False

    @property
    def chunk_samples(self) -> int:
        """Number of 16 kHz samples per chunk."""
        return int(round(self.chunk_seconds * SAMPLE_RATE))

    @property
    def running(self) -> bool:
        """True between :meth:`start` and :meth:`stop`."""
        return self._running

    @classmethod
    @abstractmethod
    def check(cls) -> SourceStatus:
        """Report whether the backend can run on this machine."""

    @abstractmethod
    def start(self) -> None:
        """Open the stream."""

    @abstractmethod
    def stop(self) -> None:
        """Close the stream and release the device."""

    @abstractmethod
    def read(self, timeout: float = 1.0) -> Optional[np.ndarray]:
        """Return the next chunk, or ``None`` at end of stream / timeout."""

    def stream(self) -> Iterator[np.ndarray]:
        """Yield chunks until the source ends or :meth:`stop` is called."""
        while self._running:
            chunk = self.read()
            if chunk is None:
                if self.is_finite:
                    break
                continue
            yield chunk

    @property
    def is_finite(self) -> bool:
        """True for sources that end on their own (files)."""
        return False

    def __enter__(self) -> "AudioSource":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()


# --------------------------------------------------------------------------- #
# Device input (microphone / VB-Cable)
# --------------------------------------------------------------------------- #
class DeviceInputSource(AudioSource):
    """Capture from an input device with ``sounddevice``.

    For VB-Cable route OBS/Discord/game audio to "CABLE Input" and select
    "CABLE Output" here.

    Args:
        device: Device index or name substring; ``None`` uses the system default.
        chunk_seconds: Chunk length in seconds.
    """

    name = "VB-Cable / Virtual Input"

    def __init__(self, device: Union[int, str, None] = None,
                 chunk_seconds: float = DEFAULT_CHUNK_SECONDS) -> None:
        super().__init__(chunk_seconds)
        self.device = device
        self._queue: "queue.Queue[np.ndarray]" = queue.Queue()   # unbounded: never drop
        self._stream = None
        self._native_rate = SAMPLE_RATE
        self._resampler: Optional[StreamResampler] = None
        self.overflows = 0      # driver-reported input overflows (should stay 0)

    @classmethod
    def check(cls) -> SourceStatus:
        try:
            import sounddevice as sd

            inputs = [d for d in sd.query_devices() if d["max_input_channels"] > 0]
        except Exception as err:  # noqa: BLE001
            return SourceStatus(False, f"sounddevice is not available: {err}")
        if not inputs:
            return SourceStatus(False, "No input device found.")
        return SourceStatus(True, f"{len(inputs)} input device(s) available.")

    @staticmethod
    def list_devices() -> list[dict]:
        """Return input devices as ``[{"index", "name", "channels", "rate"}]``."""
        try:
            import sounddevice as sd

            return [
                {"index": i, "name": d["name"], "channels": d["max_input_channels"],
                 "rate": int(d["default_samplerate"]), "hostapi": int(d["hostapi"])}
                for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0
            ]
        except Exception:  # noqa: BLE001
            return []

    @staticmethod
    def list_microphones() -> list[dict]:
        """Simple mic list for non-technical users.

        Keeps one host API (the system default's), so each physical mic shows once,
        and hides virtual cables. The default device comes first.
        """
        try:
            import sounddevice as sd

            default = sd.default.device[0]
            default = int(default) if default is not None and default >= 0 else None
            host = int(sd.query_devices(default)["hostapi"]) if default is not None else None
        except Exception:  # noqa: BLE001
            return []
        mics = [d for d in DeviceInputSource.list_devices()
                if (host is None or d["hostapi"] == host)
                and "cable" not in d["name"].lower()
                and "sound mapper" not in d["name"].lower()
                and "stereo mix" not in d["name"].lower()]
        mics.sort(key=lambda d: d["index"] != default)
        for d in mics:
            d["default"] = d["index"] == default
        return mics

    def start(self) -> None:
        import sounddevice as sd

        info = sd.query_devices(self.device, "input")
        channels = min(2, int(info["max_input_channels"])) or 1
        # Ask the driver for 16 kHz first (MME / DirectSound resample cleanly).
        # If it refuses, capture at the native rate and resample with state.
        try:
            sd.check_input_settings(device=self.device, channels=channels,
                                    samplerate=SAMPLE_RATE, dtype="float32")
            self._native_rate = SAMPLE_RATE
            self._resampler = None
        except Exception:  # noqa: BLE001
            self._native_rate = int(info["default_samplerate"])
            self._resampler = StreamResampler(self._native_rate)
        blocksize = int(self._native_rate * self.chunk_seconds)
        self.overflows = 0

        def _callback(indata: np.ndarray, frames: int, t: object, status: object) -> None:
            # Audio thread: copy and hand off only. No resampling, ASR, logging or
            # locks here, and the queue has no size limit, so no frame is dropped.
            if status:
                self.overflows += 1
            self._queue.put_nowait(indata.copy())

        self._stream = sd.InputStream(
            device=self.device, channels=channels, samplerate=self._native_rate,
            blocksize=blocksize, dtype="float32", callback=_callback,
        )
        self._stream.start()
        self._running = True

    def stop(self) -> None:
        self._running = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None

    def read(self, timeout: float = 1.0) -> Optional[np.ndarray]:
        try:
            block = self._queue.get(timeout=timeout)
        except queue.Empty:
            return None
        mono = block.mean(axis=1) if block.ndim == 2 else block
        mono = np.asarray(mono, dtype=np.float32)
        if self._resampler is not None:
            # Stateful: chunk edges join smoothly. Per-chunk resample_poly used to
            # add a click at every 0.5 s edge, which sounded choppy.
            mono = self._resampler.process(mono)
        return np.clip(mono, -1.0, 1.0).astype(np.float32, copy=False)


# --------------------------------------------------------------------------- #
# WASAPI loopback (Windows only)
# --------------------------------------------------------------------------- #
class WasapiLoopbackSource(AudioSource):
    """Capture what the Windows speakers play, via PyAudioWPatch loopback.

    Args:
        device_name: Substring of the output device; ``None`` uses the default speakers.
        chunk_seconds: Chunk length in seconds.
    """

    name = "WASAPI Loopback"

    def __init__(self, device_name: Optional[str] = None,
                 chunk_seconds: float = DEFAULT_CHUNK_SECONDS) -> None:
        super().__init__(chunk_seconds)
        self.device_name = device_name
        self._pa = None
        self._stream = None
        self._native_rate = SAMPLE_RATE
        self._channels = 2
        self._frames = 0

    @classmethod
    def check(cls) -> SourceStatus:
        if sys.platform != "win32":
            return SourceStatus(False, "WASAPI loopback only works on Windows.")
        try:
            import pyaudiowpatch  # noqa: F401
        except Exception:  # noqa: BLE001
            return SourceStatus(False, "Install PyAudioWPatch to capture speaker audio.")
        return SourceStatus(True, "Windows speaker loopback is available.")

    def _find_loopback(self) -> dict:
        """Return the PyAudio device info of the loopback endpoint to open."""
        import pyaudiowpatch as pyaudio

        pa = self._pa
        if self.device_name:
            for dev in pa.get_loopback_device_info_generator():
                if self.device_name.lower() in dev["name"].lower():
                    return dev
            raise RuntimeError(f"No loopback device matches '{self.device_name}'.")

        wasapi = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        speakers = pa.get_device_info_by_index(wasapi["defaultOutputDevice"])
        if speakers.get("isLoopbackDevice"):
            return speakers
        for dev in pa.get_loopback_device_info_generator():
            if speakers["name"] in dev["name"]:
                return dev
        raise RuntimeError("Default speakers have no loopback endpoint.")

    def start(self) -> None:
        status = self.check()
        if not status.ready:
            raise RuntimeError(status.message)
        import pyaudiowpatch as pyaudio

        try:
            self._pa = pyaudio.PyAudio()
            dev = self._find_loopback()
            self._native_rate = int(dev["defaultSampleRate"])
            self._channels = max(1, int(dev["maxInputChannels"]))
            self._frames = int(self._native_rate * self.chunk_seconds)
            self._stream = self._pa.open(
                format=pyaudio.paFloat32, channels=self._channels, rate=self._native_rate,
                input=True, input_device_index=dev["index"], frames_per_buffer=self._frames,
            )
        except Exception:
            self.stop()
            raise
        self._running = True

    def stop(self) -> None:
        self._running = False
        try:
            if self._stream is not None:
                self._stream.stop_stream()
                self._stream.close()
        except Exception:  # noqa: BLE001 - closing a dead stream is harmless
            pass
        finally:
            self._stream = None
        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:  # noqa: BLE001
                pass
            self._pa = None

    def read(self, timeout: float = 1.0) -> Optional[np.ndarray]:
        if self._stream is None:
            return None
        try:
            raw = self._stream.read(self._frames, exception_on_overflow=False)
        except Exception:  # noqa: BLE001 - device unplugged / stream closed
            return None
        block = np.frombuffer(raw, dtype=np.float32).reshape(-1, self._channels)
        return to_mono_16k(block, self._native_rate)


# --------------------------------------------------------------------------- #
# File simulator
# --------------------------------------------------------------------------- #
class FileSimulatorSource(AudioSource):
    """Play an audio file as a live stream.

    Args:
        source: Path, bytes, or a binary buffer of a ``.wav`` / ``.mp3`` file.
        filename: Original filename (helps format detection for byte input).
        chunk_seconds: Chunk length in seconds.
        realtime: If True, :meth:`read` sleeps so chunks arrive at wall-clock speed.
            If False, chunks arrive as fast as possible (fast-forward preview).
        speed: Playback speed multiplier when ``realtime`` is True.
    """

    name = "File Simulator"

    def __init__(self, source: Union[str, Path, bytes, io.BytesIO], filename: str = "",
                 chunk_seconds: float = DEFAULT_CHUNK_SECONDS, realtime: bool = True,
                 speed: float = 1.0) -> None:
        super().__init__(chunk_seconds)
        self.audio: np.ndarray = load_audio_file(source, filename)
        self.realtime = realtime
        self.speed = max(0.1, float(speed))
        self._pos = 0
        self._t0 = 0.0

    @classmethod
    def check(cls) -> SourceStatus:
        if ffmpeg_available():
            return SourceStatus(True, "Ready for .wav and .mp3 files.")
        return SourceStatus(True, "Ready for .wav files. Install ffmpeg to open .mp3.")

    @property
    def is_finite(self) -> bool:
        return True

    @property
    def duration(self) -> float:
        """File length in seconds."""
        return self.audio.size / SAMPLE_RATE

    @property
    def position(self) -> float:
        """Playback position in seconds."""
        return self._pos / SAMPLE_RATE

    def start(self) -> None:
        self._pos = 0
        self._t0 = time.perf_counter()
        self._running = True

    def stop(self) -> None:
        self._running = False

    def read(self, timeout: float = 1.0) -> Optional[np.ndarray]:
        if not self._running or self._pos >= self.audio.size:
            self._running = False
            return None
        end = min(self._pos + self.chunk_samples, self.audio.size)
        chunk = self.audio[self._pos:end]
        if self.realtime:
            due = self._t0 + (end / SAMPLE_RATE) / self.speed
            wait = due - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
        self._pos = end
        return chunk.copy()


# --------------------------------------------------------------------------- #
# Output (censored audio back to OBS)
# --------------------------------------------------------------------------- #
class DeviceOutputSink:
    """Play censored audio on an output device, e.g. "CABLE Input" for OBS.

    PortAudio resamples 16 kHz to the device rate on MME/DirectSound devices.
    Call it like a function: ``sink(chunk)``.

    Args:
        device: Output device index or name substring.
    """

    def __init__(self, device: Union[int, str]) -> None:
        import sounddevice as sd

        self._stream = sd.OutputStream(device=device, channels=1, samplerate=SAMPLE_RATE,
                                       dtype="float32")
        self._stream.start()

    @staticmethod
    def list_devices() -> list[dict]:
        """Return output devices as ``[{"index", "name", "channels", "rate"}]``."""
        try:
            import sounddevice as sd

            return [
                {"index": i, "name": d["name"], "channels": d["max_output_channels"],
                 "rate": int(d["default_samplerate"])}
                for i, d in enumerate(sd.query_devices()) if d["max_output_channels"] > 0
            ]
        except Exception:  # noqa: BLE001
            return []

    def __call__(self, chunk: np.ndarray) -> None:
        if chunk.size:
            self._stream.write(np.ascontiguousarray(chunk, dtype=np.float32).reshape(-1, 1))

    def close(self) -> None:
        """Stop and release the device."""
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:  # noqa: BLE001
            pass


SOURCES: dict[str, type[AudioSource]] = {
    FileSimulatorSource.name: FileSimulatorSource,
    DeviceInputSource.name: DeviceInputSource,
    WasapiLoopbackSource.name: WasapiLoopbackSource,
}
"""UI label -> source class."""
