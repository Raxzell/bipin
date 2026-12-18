# Bipin

Real-Time Profanity & Blacklist Audio Filter. Version 0.1 (modular prototype), built for the Speech Recognition course final project (COMP6822001).

Bipin holds audio in a short buffer (1.5 to 5.0 seconds). While the audio waits there, Bipin finds speech, turns it into words, and checks each word against a word list. Banned words get a 1000 Hz beep or silence before the audio plays. All speech recognition runs locally with Faster-Whisper. No external speech recognition API is used.

## Features

- **Three input modes**: Upload File, Record Audio (in the browser), and Live Mic (real-time, with a live partial transcript).
- **Local ASR**: Faster-Whisper `tiny` (fast) or `base` (accurate), int8 on CPU, with Silero VAD in front.
- **Three matching methods**: Exact, Fuzzy (rapidfuzz) and Phonetic (Indonesian + English sound codes).
- **Word list**: categories you can turn on or off, a custom blacklist, and a whitelist of safe words.
- **Result view**: original vs. censored players side by side, WAV download, a transcription with censored words in red, a dual waveform, and a word log with latency details.
- **Anti-hallucination**: repetition penalty and compression-ratio checks in Whisper, plus clean-up of repeated phrases in the transcript.

## Architecture

```
audio source ──> RingBuffer (holds `delay` s) ──> censored output (player / file)
                     │
       every 1.0 s   ▼  newest 2.5 s window
          Silero VAD ─> Faster-Whisper ─> Matcher ─> mask word ± 0.1 s (beep / mute)
```

Live Mic uses three stages, so audio is never dropped while Whisper is busy:

```
sound card callback ──> capture thread (full recording) ──> ASR thread (pipeline)
```

| File | Role |
| --- | --- |
| `app.py` | Streamlit UI (English): three input modes, word list drawer, advanced settings, result monitor |
| `cli_test.py` | Command-line test: model-free self-test, or a full run on a file |
| `kamus.json` | Word list: categories `id_umum`, `id_daerah`, `en_gaming`, `hate_speech`, `slang_ekspresi_ringan`, `custom_blacklist`, plus a `whitelist` |
| `core/pipeline.py` | `CensorPipeline` runs VAD, ASR, matching, masking and the running transcript. `LiveRunner` runs it live on separate capture and ASR threads. |
| `core/audio_sources.py` | `FileSimulatorSource`, `DeviceInputSource` (microphone), `StreamResampler`, plus roadmap sources (`WasapiLoopbackSource`, `DeviceOutputSink`) |
| `core/vad.py` | Silero VAD (ONNX copy bundled with faster-whisper; falls back to PyTorch, then an energy gate) |
| `core/asr_engines.py` | `FasterWhisperEngine` and hallucination clean-up. `VoskEngine` and `CloudAPIEngine` stay for the CLI only. |
| `core/matchers.py` | `ExactMatcher`, `FuzzyMatcher`, `PhoneticMatcher`, whitelist checks, `kamus.json` helpers |
| `core/buffer.py` | `RingBuffer`, beep / mute masking with 5 ms crossfades |
| `utils/audio_metrics.py` | Latency tracker, WAV export, dual waveform chart (Plotly) |
| `assets/Test Case/` | Test clips `TC-01.mp4` to `TC-04.mp4` |
| `bipin-prototype/` | HTML design prototype that `app.py` follows |
| `mini_prd_technical_spec_bipin.md` | Product and technical spec |

### Data contracts

- Audio chunk: `np.ndarray`, `float32`, mono, 16000 Hz.
- ASR output: `[{"word": str, "start": float, "end": float, "confidence": float}]`
- Matcher output: `[{"word": str, "matched_term": str, "score": float, "start": float, "end": float}]` (`score` is 0 to 100)

Timestamps are stream seconds, counted from the moment the stream started.

## Install

Requires Python 3.10 or newer.

```
git clone https://github.com/Raxzell/bipin.git
cd bipin
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate`.

The first run downloads the Whisper model from Hugging Face (`tiny` is about 75 MB). That first run needs internet. After that, everything runs offline.

### ffmpeg

Needed for `.mp3` and video files when your libsndfile cannot decode them. `.wav` works without it. On Windows, run `winget install Gyan.FFmpeg`, then open a new terminal.

## Run the app

```
streamlit run app.py
```

Then open the local URL Streamlit prints (by default `http://localhost:8501`).

### Layout

The look follows `bipin-prototype/`. Light theme by default. Switch to dark in the Streamlit menu (top right, Settings, Theme).

- **Top bar**: mode switch (Upload File / Record Audio / Live Mic), `Word List` (Categories, Blacklist, Whitelist) and `Advanced Settings`.
- **Console**: speech language (Indonesian / English / Mixed), censor effect (`Beep 1000 Hz` or `Mute`), the input for the active mode, and the `Stop` / `Process Audio` (or `Start Live`) buttons.
- **Advanced Settings**: model accuracy (`Fast (tiny)` or `Accurate (base)`), word matching (Exact / Fuzzy / Phonetic) and similarity threshold, buffer delay, and simulation speed for files (`Fast Process` or `Real-time`).

### How to use

1. Pick a mode. Drop a file, record and stop, or choose a microphone.
2. Press `Process Audio` (or `Start Live`). A progress bar shows for files. In Live Mic, the transcript updates while you speak (dark words are final, grey words may still change) with latency and status (`Listening`, `Speech Detected`, `Censored`).
3. Press `Stop` to end early. In Live Mic, Stop finishes the waiting audio and keeps the whole session.
4. Read the result:
   - one summary line, for example `2 words censored · Latency 596 ms (safe)`
   - `Original Audio` and `Censored Audio` players side by side, with `Download WAV`
   - `Transcription`, with censored words in red (hover a word to see its time)
   - `View Waveform (Original vs. Censored)`, closed by default
   - `View Word Log & Technical Details`, closed by default

Each mode keeps its own last result, so switching modes does not mix them.

Category checkboxes, blacklist words, and whitelist words are saved to `kamus.json` right away.

### Whitelist

`kamus.json` has a top-level `"whitelist"` for safe words and phrases, for example `assassin` or `anjing laut`. It starts empty. Add words in `Word List`, then `Whitelist`. Every matcher checks the whitelist first. A word or a multi-word phrase on the whitelist is never censored, even when it looks or sounds like a blacklist term.

## CLI

```
python cli_test.py --selftest
python cli_test.py "assets/Test Case/TC-01.mp4" --lang id --matcher fuzzy
python cli_test.py clip.mp3 --lang en --matcher phonetic --threshold 85 --delay 3 --mode mute --realtime
```

`--selftest` needs no AI model. It checks the matchers, whitelist, buffer, beep and mute, the pipeline, the live threads, the transcript and the resampler (53 checks). A full run prints the censor log and latency, and writes `out/<name>_censored.wav`. Run `python cli_test.py -h` for all options.

## Future work / Roadmap

- **Streaming to OBS**: capture VB-Cable or the PC speakers (`WasapiLoopbackSource`, Windows only, needs PyAudioWPatch), and send censored audio to `CABLE Input` for OBS (`DeviceOutputSink`). The code is in `core/`. Only the UI is missing.
- Run Whisper on the GPU to lower latency for the `base` model.

## Notes and limits

- Whisper `tiny` is weak at Indonesian. If words are missed, switch to `base`, which is slower but more accurate.
- Each ASR run must finish within the buffer delay, or words leave the buffer before they are masked. The log marks those words as "late". Keep RTF below 1.0. If it goes above 1.0, use a longer delay, the `tiny` model, or a faster CPU.
- Words of 3 letters or fewer (`asu`, `cok`) are matched exactly in Fuzzy and Phonetic mode. This avoids false hits on everyday words like "aku" or "asi".
- Vosk is not offered in the UI because it has no official Indonesian model.
