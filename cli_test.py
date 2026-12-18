"""Bipin command-line test for the core modules (stages 1-5).

Two modes:

``python cli_test.py --selftest``
    No AI model needed. Builds a synthetic clip with fake ASR words, runs all three
    matchers, streams it through the RingBuffer and checks the censoring.

``python cli_test.py path/to/audio.wav [options]``
    Full streaming pipeline: FileSimulatorSource -> RingBuffer -> Silero VAD ->
    ASR engine -> matcher -> Beep/Mute. Prints the censorship log and latency, and
    writes ``out/<name>_censored.wav``.

Run ``python cli_test.py -h`` for all options.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from core import SAMPLE_RATE
from core.asr_engines import CloudAPIEngine, FasterWhisperEngine, VoskEngine
from core.asr_engines import ASREngine, EngineStatus
from core.audio_sources import FileSimulatorSource, SOURCES
from core.buffer import RingBuffer, apply_censor
from core.matchers import (MATCHERS, ExactMatcher, FuzzyMatcher, PhoneticMatcher,
                           collect_terms, collect_whitelist, load_kamus, phonetic_code)
from core.pipeline import CENSORED, STANDBY, CensorPipeline
from core.vad import SileroVAD
from utils.audio_metrics import rms_dbfs, to_wav_bytes, waveform_comparison

OUT_DIR = Path(__file__).resolve().parent / "out"


class ScriptedEngine(ASREngine):
    """Fake ASR for model-free tests: returns scripted words inside the window."""

    name = "Scripted"

    def __init__(self, words: list[dict]) -> None:
        super().__init__("id")
        self.words = words
        self._offset = 0.0

    def status(self) -> EngineStatus:
        return EngineStatus(True, "scripted")

    def transcribe(self, audio: np.ndarray, offset: float = 0.0) -> list[dict]:
        self._offset = offset
        return super().transcribe(audio, offset)

    def _transcribe(self, audio: np.ndarray) -> list[dict]:
        t0, t1 = self._offset, self._offset + audio.size / SAMPLE_RATE
        # Only words fully heard in this window, relative to the window start.
        return [dict(w, start=w["start"] - t0, end=w["end"] - t0)
                for w in self.words if w["start"] >= t0 and w["end"] <= t1]


class ToneLiveSource(FileSimulatorSource):
    """Behaves like a live device (never 'finite') but plays a fixed array."""

    def __init__(self, audio: np.ndarray) -> None:
        self.audio = audio
        self.chunk_seconds = 0.5
        self._running = False
        self.realtime, self.speed, self._pos, self._t0 = False, 1.0, 0, 0.0

    @property
    def is_finite(self) -> bool:
        return False
MATCHER_KEYS = {"exact": "Exact Match", "fuzzy": "Fuzzy Match", "phonetic": "Phonetic Match"}


# --------------------------------------------------------------------------- #
# Self-test (no models)
# --------------------------------------------------------------------------- #
def _check(label: str, ok: bool) -> bool:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    return ok


def selftest() -> int:
    """Run model-free checks. Returns a process exit code."""
    results: list[bool] = []
    terms = collect_terms(load_kamus())
    print(f"kamus.json: {len(terms)} terms loaded")

    print("\nPhonetic codes")
    results.append(_check("anjing == anjeng",
                          phonetic_code("anjing") == phonetic_code("anjeng") == "ANJN"))
    results.append(_check("bangsat == bangsad", phonetic_code("bangsat") == phonetic_code("bangsad")))

    words = [
        {"word": "halo", "start": 0.20, "end": 0.50, "confidence": 0.9},
        {"word": "anjiiing", "start": 0.60, "end": 1.00, "confidence": 0.8},
        {"word": "aku", "start": 1.10, "end": 1.30, "confidence": 0.9},
        {"word": "bangsad", "start": 1.40, "end": 1.90, "confidence": 0.7},
        {"word": "kill", "start": 2.00, "end": 2.20, "confidence": 0.9},
        {"word": "yourself", "start": 2.25, "end": 2.70, "confidence": 0.9},
        {"word": "bobo", "start": 2.80, "end": 3.10, "confidence": 0.9},
        {"word": "Kompetitor!", "start": 3.20, "end": 3.80, "confidence": 0.9},
    ]
    print("\nMatchers")
    expected = {
        "Exact Match": {"anjing", "kill yourself", "kompetitor"},
        "Fuzzy Match": {"anjing", "bangsat", "kill yourself", "kompetitor"},
        "Phonetic Match": {"anjing", "bangsat", "kill yourself", "kompetitor"},
    }
    keys = {"word", "matched_term", "score", "start", "end"}
    for cls in (ExactMatcher, FuzzyMatcher, PhoneticMatcher):
        hits = cls(terms).match(words)
        found = {h["matched_term"] for h in hits}
        print(f"  {cls.name:15s} -> " + ", ".join(f"{h['word']}~{h['matched_term']} "
                                                  f"({h['score']:.0f}%)" for h in hits))
        results.append(_check(f"{cls.name} contract keys", all(set(h) == keys for h in hits)))
        results.append(_check(f"{cls.name} finds {sorted(expected[cls.name])}",
                              found == expected[cls.name]))

    print("\nWhitelist")
    # Fixed list, so the test does not depend on what the user keeps in kamus.json.
    safe = ["assassin", "anjing laut", "classic"]
    print(f"  kamus.json whitelist currently has {len(collect_whitelist(load_kamus()))} word(s)")
    wl_words = [
        {"word": "lihat", "start": 0.0, "end": 0.3, "confidence": 0.9},
        {"word": "anjing", "start": 0.4, "end": 0.8, "confidence": 0.9},
        {"word": "laut", "start": 0.85, "end": 1.1, "confidence": 0.9},
        {"word": "itu", "start": 1.2, "end": 1.4, "confidence": 0.9},
        {"word": "assassin", "start": 1.5, "end": 2.0, "confidence": 0.9},
        {"word": "dasar", "start": 2.1, "end": 2.4, "confidence": 0.9},
        {"word": "anjing", "start": 2.5, "end": 2.9, "confidence": 0.9},
    ]
    wl_terms = terms + ["asasin"]          # fuzzy/phonetic would hit "assassin" without whitelist
    for cls in (ExactMatcher, FuzzyMatcher, PhoneticMatcher):
        without = {(h["matched_term"], h["start"]) for h in cls(wl_terms).match(wl_words)}
        hits = cls(wl_terms, whitelist=safe).match(wl_words)
        got = [(h["matched_term"], h["start"]) for h in hits]
        results.append(_check(f"{cls.name}: only the 2nd 'anjing' censored (got {got})",
                              got == [("anjing", 2.5)]))
        if cls is not ExactMatcher:
            results.append(_check(f"{cls.name}: whitelist removed a real false positive",
                                  len(without) > len(got)))
    m = FuzzyMatcher(wl_terms, whitelist=safe)
    m.set_whitelist([])
    results.append(_check("set_whitelist([]) turns protection off",
                          ("anjing", 0.4) in {(h["matched_term"], h["start"]) for h in m.match(wl_words)}))

    print("\nRingBuffer streaming (delay 3.0 s, chunks 0.5 s)")
    dur = 5.0
    t = np.arange(int(dur * SAMPLE_RATE)) / SAMPLE_RATE
    clip = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    hits = FuzzyMatcher(terms).match(words)
    buf = RingBuffer(delay=3.0)
    out: list[np.ndarray] = []
    late = 0.0
    step = SAMPLE_RATE // 2
    for i in range(0, clip.size, step):
        buf.push(clip[i:i + step])
        for h in hits:                       # censor as soon as the word is fully heard
            if buf.write_time - 0.5 < h["end"] <= buf.write_time:
                late += buf.censor(h["start"], h["end"], mode="beep").late_seconds
        out.append(buf.pop_ready())
    out.append(buf.flush())
    streamed = np.concatenate(out)
    offline = apply_censor(clip, hits, mode="beep")
    results.append(_check("output length == input length", streamed.size == clip.size))
    results.append(_check("nothing censored late", late == 0.0))
    results.append(_check("streamed == offline censor",
                          bool(np.allclose(streamed, offline, atol=1e-5))))
    a = int((0.60 - 0.1) * SAMPLE_RATE) + 200
    b = int((1.00 + 0.1) * SAMPLE_RATE) - 200
    beep = streamed[a:b]
    spectrum = np.abs(np.fft.rfft(beep))
    peak_hz = np.argmax(spectrum) * SAMPLE_RATE / beep.size
    results.append(_check(f"beep peak at 1000 Hz (got {peak_hz:.0f} Hz)", abs(peak_hz - 1000) < 5))

    muted = apply_censor(clip, hits, mode="mute")
    results.append(_check("mute writes silence", float(np.max(np.abs(muted[a:b]))) < 1e-6))
    results.append(_check("audio outside segments untouched",
                          bool(np.allclose(streamed[:int(0.4 * SAMPLE_RATE)],
                                           clip[:int(0.4 * SAMPLE_RATE)]))))

    late_buf = RingBuffer(delay=1.5)
    late_buf.push(np.zeros(4 * SAMPLE_RATE, dtype=np.float32))
    late_buf.pop_ready()
    r = late_buf.censor(0.5, 1.0)
    results.append(_check("late segment reported", r.late_seconds > 0 and not r.fully_masked))
    results.append(_check("delay clamped to 1.5-5.0",
                          RingBuffer(delay=9).delay == 5.0 and RingBuffer(delay=0.2).delay == 1.5))

    print("\nVAD")
    vad = SileroVAD()
    print(f"  backend: {vad.backend} ({vad.message})")
    silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
    results.append(_check("silence has no speech", not vad.has_speech(silence)))

    print("\nEngine and source status")
    for eng in (VoskEngine(), CloudAPIEngine(api_key="")):
        st = eng.status()
        print(f"  {eng.name:15s} ready={st.ready}  {st.message}")
        results.append(_check(f"{eng.name} not configured -> transcribe() returns []",
                              st.ready or eng.transcribe(clip) == []))
    for name, cls in SOURCES.items():
        st = cls.check()
        print(f"  {name:25s} ready={st.ready}  {st.message}")

    print("\nCensorPipeline (scripted ASR, VAD off)")
    pipe = CensorPipeline(ScriptedEngine(words), FuzzyMatcher(terms), vad=None, delay=3.0)
    results.append(_check("status Standby before start", pipe.status() == STANDBY))
    statuses: set[str] = set()
    outs = []
    for i in range(0, clip.size, step):
        outs.append(pipe.process(clip[i:i + step]))
        statuses.add(pipe.status())
    outs.append(pipe.finish())
    piped = np.concatenate(outs)
    snap = pipe.snapshot()
    results.append(_check("pipeline output length == input", piped.size == clip.size))
    results.append(_check(f"pipeline logged 4 words once each (got {snap.words_censored})",
                          snap.words_censored == 4))
    results.append(_check("pipeline nothing late", snap.late_seconds == 0.0))
    results.append(_check("pipeline == offline censor", bool(np.allclose(piped, offline, atol=1e-5))))
    results.append(_check("status reached Censored", CENSORED in statuses))
    tr = pipe.transcript()
    tr_words = [w["word"] for w in tr]
    results.append(_check(f"live transcript has every word once ({len(tr_words)}/{len(words)})",
                          len(tr_words) == len(words) and len(set(
                              (w["word"], w["start"]) for w in tr)) == len(words)))
    results.append(_check("transcript all final after finish", all(w["final"] for w in tr)))
    results.append(_check("transcript marks censored words",
                          {w["word"] for w in tr if w["censored"]}
                          == {"anjiiing", "bangsad", "kill", "yourself", "Kompetitor!"}))
    results.append(_check("censored_audio aligned with original",
                          pipe.censored_audio().size == pipe.original_audio()[0].size))
    fig = waveform_comparison(pipe.original_audio()[0], pipe.censored_audio(), pipe.segments())
    results.append(_check("waveform figure has 2 traces + 8 bands",
                          len(fig.data) == 2 and len(fig.layout.shapes) == 8))

    print("\nLiveRunner (background thread)")
    from core.pipeline import LiveRunner
    live = CensorPipeline(ScriptedEngine(words), FuzzyMatcher(terms), vad=None,
                          delay=3.0, history_seconds=30)
    sunk: list[np.ndarray] = []
    runner = LiveRunner(live, ToneLiveSource(clip), sink=sunk.append)
    runner.start()
    deadline = time.time() + 10
    while runner.running and time.time() < deadline:
        live.snapshot()              # UI thread reads while capture thread writes
        time.sleep(0.01)
    runner.stop()
    total = sum(a.size for a in sunk)
    results.append(_check(f"live thread finished without error ({runner.error})",
                          runner.error is None and not runner.running))
    results.append(_check("live sink got all audio", total == clip.size))
    results.append(_check("live recording is the full raw input",
                          bool(np.array_equal(runner.recording(), clip))))
    results.append(_check("live censored output matches offline censor",
                          bool(np.allclose(live.censored_audio(), offline, atol=1e-5))))

    print("\nLive capture under slow ASR")

    class SlowEngine(ScriptedEngine):
        def _transcribe(self, audio):
            time.sleep(0.15)                 # ASR slower than the capture rate
            return super()._transcribe(audio)

    slow = CensorPipeline(SlowEngine(words), FuzzyMatcher(terms), vad=None, delay=3.0)
    r2 = LiveRunner(slow, ToneLiveSource(clip))
    r2.start()
    time.sleep(0.05)
    r2.stop()                                # stop early: waiting audio must still be done
    results.append(_check("slow ASR: no frame lost from recording",
                          r2.recording().size == clip.size))
    results.append(_check("slow ASR: whole session censored after Stop",
                          slow.censored_audio().size == clip.size
                          and slow.snapshot().words_censored == 4))

    print("\nTranscript keeps words when a window hears nothing")

    class FlakyEngine(ScriptedEngine):
        calls = 0

        def _transcribe(self, audio):
            FlakyEngine.calls += 1
            return [] if FlakyEngine.calls % 2 == 0 else super()._transcribe(audio)

    flaky = CensorPipeline(FlakyEngine(words), FuzzyMatcher(terms), vad=None, delay=3.0)
    for i in range(0, clip.size, step):
        flaky.process(clip[i:i + step])
        if i == 3 * step:
            seen_mid = [w["word"] for w in flaky.transcript()]
    flaky.finish()
    got = [w["word"] for w in flaky.transcript()]
    results.append(_check(f"flaky ASR: no word vanished ({len(got)}/{len(words)})",
                          got == [w["word"] for w in words]))
    results.append(_check("flaky ASR: text shown mid-stream is still there at the end",
                          all(w in got for w in seen_mid)))

    print("\nHallucination clean-up")
    from core.asr_engines import collapse_repeats, drop_char_loops

    def _w(text):
        return [{"word": t, "start": i * 0.3, "end": i * 0.3 + 0.25, "confidence": 1.0}
                for i, t in enumerate(text.split())]

    loop = collapse_repeats(_w("lihat di bawah di bawah di bawah di bawah di bawah ya"))
    results.append(_check(f"2-word loop collapsed ({' '.join(w['word'] for w in loop)})",
                          [w["word"] for w in loop] == ["lihat", "di", "bawah", "ya"]))
    keep3 = collapse_repeats(_w("anjing anjing anjing"))
    results.append(_check("3 repeats kept (real speech)", len(keep3) == 3))
    one = collapse_repeats(_w("ya ya ya ya ya ya oke"))
    results.append(_check("1-word loop collapsed", [w["word"] for w in one] == ["ya", "oke"]))
    chars = drop_char_loops(_w("halo hahahahahahahahahahahaha anjiiing terimakasih"))
    results.append(_check("char loop > 20 dropped, normal words kept",
                          [w["word"] for w in chars] == ["halo", "anjiiing", "terimakasih"]))

    print("\nRed marks follow the censor log")
    shifted = CensorPipeline(ScriptedEngine(words), FuzzyMatcher(terms), vad=None, delay=3.0)
    for i in range(0, clip.size, step):
        shifted.process(clip[i:i + step])
    shifted.finish()
    # Transcript lost the word "Kompetitor!" (e.g. replaced by another window).
    shifted._committed = [w for w in shifted._committed if w["word"] != "Kompetitor!"]
    red = [w["word"] for w in shifted.transcript() if w["censored"]]
    results.append(_check(f"logged word still shown red ({red})", "Kompetitor!" in red))

    print("\nStreamResampler (44.1 kHz -> 16 kHz)")
    from core.audio_sources import StreamResampler
    sr = 44100
    tone = (0.5 * np.sin(2 * np.pi * 440 * np.arange(sr * 3) / sr)).astype(np.float32)
    whole = StreamResampler(sr).process(tone)
    rs = StreamResampler(sr)
    parts = np.concatenate([rs.process(tone[i:i + 22050]) for i in range(0, tone.size, 22050)])
    results.append(_check("chunked == whole (no seams at chunk edges)",
                          parts.size == whole.size and bool(np.allclose(parts, whole, atol=1e-6))))
    results.append(_check(f"length {parts.size} ~ 48000", abs(parts.size - 48000) <= 1))
    jump = float(np.max(np.abs(np.diff(parts[2000:]))))
    results.append(_check(f"no clicks (max step {jump:.3f} < 0.12)", jump < 0.12))
    results.append(_check("live logged 4 words", live.snapshot().words_censored == 4))

    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "selftest_censored.wav").write_bytes(to_wav_bytes(streamed))
    print(f"\nWrote {OUT_DIR / 'selftest_censored.wav'}")
    passed = sum(results)
    print(f"\n{passed}/{len(results)} checks passed")
    return 0 if passed == len(results) else 1


# --------------------------------------------------------------------------- #
# Full pipeline on a file
# --------------------------------------------------------------------------- #
def build_engine(args: argparse.Namespace):
    if args.engine == "whisper":
        return FasterWhisperEngine(model_size=args.model, compute_type="int8",
                                   language=args.lang or None)
    if args.engine == "vosk":
        return VoskEngine(model_path=args.vosk_model, language=args.lang)
    return CloudAPIEngine(api_key=args.api_key, language=args.lang)


def run_file(args: argparse.Namespace) -> int:
    """Stream a file through the full pipeline and print the log."""
    print(f"Loading {args.audio} ...")
    try:
        src = FileSimulatorSource(args.audio, chunk_seconds=args.chunk, realtime=args.realtime)
    except RuntimeError as err:
        print(f"Cannot open file: {err}")
        return 2
    print(f"  {src.duration:.2f} s, {rms_dbfs(src.audio):.1f} dBFS")

    t0 = time.perf_counter()
    engine = build_engine(args)
    status = engine.status()
    print(f"ASR: {engine.name}  ready={status.ready}  {status.message} "
          f"({time.perf_counter() - t0:.1f} s)")
    if not status.ready:
        return 3
    vad = SileroVAD()
    print(f"VAD: {vad.backend}")
    terms = collect_terms(load_kamus(), extra=args.extra)
    matcher_cls = MATCHERS[MATCHER_KEYS[args.matcher]]
    matcher = matcher_cls(terms, threshold=args.threshold,
                          whitelist=collect_whitelist(load_kamus()))
    print(f"Matcher: {matcher.name}  threshold={args.threshold}  terms={len(terms)}")

    pipe = CensorPipeline(engine, matcher, vad, delay=args.delay, mode=args.mode,
                          hop=max(args.chunk, args.hop))
    print(f"\nStreaming (delay {pipe.buffer.delay:.1f} s, chunk {args.chunk:.2f} s, "
          f"ASR every {pipe.hop:.1f} s on {pipe.window:.1f} s window, "
          f"{'real-time' if args.realtime else 'fast-forward'})\n")
    print(f"{'Timestamp':>9}  {'Detected':<18} {'Matched':<16} {'Sim %':>6}  Action")
    printed = 0

    def _print_new(p: CensorPipeline, _out: np.ndarray) -> None:
        nonlocal printed
        log = p.snapshot().log
        for e in log[printed:]:
            row = e.as_row()
            print(f"{e.timestamp:9.2f}  {e.word:<18.18} {e.matched_term:<16.16} "
                  f"{e.score:6.1f}  {row['Action']}")
        printed = len(log)

    censored = pipe.run(src, on_update=_print_new)
    snap = pipe.snapshot()
    s = snap.latency
    print(f"\nWords censored: {snap.words_censored}   late audio: {snap.late_seconds:.2f} s")
    print(f"Latency per ASR run: last {s['last_ms']} ms, mean {s['mean_ms']} ms, "
          f"p95 {s['p95_ms']} ms, RTF {s['rtf']}")
    OUT_DIR.mkdir(exist_ok=True)
    dest = OUT_DIR / f"{Path(args.audio).stem}_censored.wav"
    dest.write_bytes(to_wav_bytes(censored))
    print(f"Wrote {dest}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Bipin core CLI test")
    p.add_argument("audio", nargs="?", help=".wav or .mp3 file to censor")
    p.add_argument("--selftest", action="store_true", help="model-free checks")
    p.add_argument("--engine", choices=["whisper", "vosk", "cloud"], default="whisper")
    p.add_argument("--model", choices=list(FasterWhisperEngine.SIZES), default="tiny")
    p.add_argument("--lang", default="id", help="id, en, or '' for auto-detect")
    p.add_argument("--vosk-model", default=None, help="Vosk model folder")
    p.add_argument("--api-key", default=None, help="Deepgram key (or DEEPGRAM_API_KEY)")
    p.add_argument("--matcher", choices=list(MATCHER_KEYS), default="fuzzy")
    p.add_argument("--threshold", type=float, default=85.0, help="70-100")
    p.add_argument("--delay", type=float, default=3.0, help="buffer delay 1.5-5.0 s")
    p.add_argument("--chunk", type=float, default=0.5, help="chunk length in seconds")
    p.add_argument("--hop", type=float, default=1.0, help="seconds between ASR runs")
    p.add_argument("--mode", choices=["beep", "mute"], default="beep")
    p.add_argument("--extra", nargs="*", default=[], help="extra blacklist words")
    p.add_argument("--realtime", action="store_true", help="pace at real-time speed")
    args = p.parse_args(argv)

    if args.selftest:
        return selftest()
    if not args.audio:
        p.print_help()
        return 1
    return run_file(args)


if __name__ == "__main__":
    sys.exit(main())
