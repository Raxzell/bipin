"""Bipin core package.

Module contracts (see mini_prd_technical_spec_bipin.md, section 4):

* Audio chunk: ``np.ndarray``, ``float32``, mono, 16 000 Hz.
* ASR output:  ``[{"word": str, "start": float, "end": float, "confidence": float}]``
* Matcher output: ``[{"word": str, "matched_term": str, "score": float, "start": float, "end": float}]``

Heavy dependencies (faster-whisper, vosk, sounddevice, PyAudioWPatch) are imported
lazily inside each class, so importing this package is always cheap and safe.
"""

from __future__ import annotations

SAMPLE_RATE: int = 16_000
"""Sample rate every module in Bipin works in."""

__all__ = ["SAMPLE_RATE"]
__version__ = "0.1.0"
