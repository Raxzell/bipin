/* Bipin Audio Instrument — Interactive Scope, A/B Player, Kamus Drawer, Live Mic & Light/Dark Theme */

(() => {
  "use strict";

  const SAMPLE_RATE = 16000;
  const PADDING_SEC = 0.1;

  const CATEGORIES = [
    {
      key: "id_umum",
      label: "Indonesian (General)",
      enabled: true,
      words: [
        "anjing", "anjir", "anjay", "bangsat", "babi", "bajingan", "brengsek",
        "keparat", "kampret", "goblok", "tolol", "bego", "idiot", "tai",
        "sialan", "kontol", "memek", "ngentot", "jembut", "pepek", "perek",
        "lonte", "sundal", "bacot", "setan", "iblis"
      ],
    },
    {
      key: "id_daerah",
      label: "Regional Slang",
      enabled: true,
      words: [
        "asu", "jancok", "jancuk", "cok", "cuk", "dancok", "matamu", "bajigur",
        "gathel", "goblog", "kehed", "belegug", "pantek", "kanciang", "pukimak",
        "puki", "kimak", "lancau", "cukimai"
      ],
    },
    {
      key: "en_gaming",
      label: "English & Gaming Slang",
      enabled: true,
      words: [
        "fuck", "fucking", "motherfucker", "shit", "bullshit", "bitch",
        "asshole", "bastard", "dick", "pussy", "cunt", "damn", "wtf", "stfu",
        "noob", "trash", "loser", "dumbass"
      ],
    },
    {
      key: "hate_speech",
      label: "Hate Speech",
      enabled: true,
      words: [
        "nigger", "nigga", "faggot", "retard", "kafir", "cina lu",
        "monyet lu", "cacat lu", "kill yourself", "kys"
      ],
    },
  ];

  const LIVE_TEST_PHRASES = [
    { word: "anjing", matched: "anjing", score: 100.0, cat: "id_umum" },
    { word: "goblok", matched: "goblok", score: 100.0, cat: "id_umum" },
    { word: "competitor", matched: "kompetitor", score: 90.0, cat: "custom_blacklist" },
    { word: "shit", matched: "shit", score: 100.0, cat: "en_gaming" },
    { word: "jancok", matched: "jancok", score: 100.0, cat: "id_daerah" },
  ];

  const state = {
    theme: "light",
    lang: "id",
    mode: "beep",
    asr: "Faster-Whisper",
    whisperSize: "tiny",
    voskPath: "models/vosk-model-id",
    dgKey: "",
    speed: "fast",
    matcher: "Fuzzy",
    threshold: 85,
    delay: 3.0,
    inputMode: "file",
    blacklist: ["kompetitor"],
    whitelist: ["assassin", "anjing laut"],
    inputs: { file: null, record: null },
    results: { file: null, record: null },
    isProcessing: false,
    cancelProcessing: false,
    isRecording: false,
    recStartAt: 0,
    recTimerId: null,
    recRafId: null,
    recLevel: 0.08,
    recStream: null,
    recAudioCtx: null,
    recChunks: [],
    activeTrack: "cens",
    currentTime: 0,
    isPlaying: false,
    hoverTime: null,
    activeRowIdx: -1,
    audioOrig: null,
    audioCens: null,
    audioOrigUrl: null,
    audioCensUrl: null,
    playRafId: null,
    liveRunning: false,
    liveStartAt: 0,
    liveHits: [],
    liveSamples: new Float32Array(180),
    liveVadFlags: new Uint8Array(180),
    liveHitFlags: new Uint8Array(180),
    liveTickId: null,
    liveStream: null,
    liveAudioCtx: null,
    liveAnalyser: null,
    liveUseRealMic: false,
    liveStatus: "Standby",
    liveStatusHoldUntil: 0,
    liveLatencyMs: 0,
    livePhraseIdx: 0,
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtTimeLong(sec) {
    const s = Math.max(0, sec);
    const m = Math.floor(s / 60);
    const r = s - m * 60;
    return `${String(m).padStart(2, "0")}:${r.toFixed(2).padStart(5, "0")}`;
  }

  function fmtClockShort(sec) {
    const s = Math.max(0, Math.floor(sec));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
  }

  function getCanvasTheme() {
    if (state.theme === "dark") {
      return {
        grid: "rgba(237, 237, 237, 0.06)",
        baseline: "rgba(237, 237, 237, 0.09)",
        tickText: "#8B8B92",
        labelActive: "#F0EFEA",
        labelMuted: "#8B8B92",
        origWave: "#6AA9FF",
        censWave: "#38D389",
        bandFill: "rgba(255, 85, 38, 0.18)",
        bandEdge: "rgba(255, 85, 38, 0.55)",
        badgeBg: "#FF5526",
        badgeText: "#FFFFFF",
        hoverLine: "rgba(240, 239, 234, 0.25)",
        playhead: "#F0EFEA",
        liveIdle: "rgba(237, 237, 237, 0.16)",
        liveVad: "#E59B23",
        liveHit: "#FF5526",
        liveHitBand: "rgba(255, 85, 38, 0.22)",
        meterIdle: "rgba(237, 237, 237, 0.18)",
        meterReady: "#F0EFEA",
        meterRec: "#FF5526",
      };
    }
    return {
      grid: "rgba(24, 23, 20, 0.06)",
      baseline: "rgba(24, 23, 20, 0.11)",
      tickText: "#706B62",
      labelActive: "#181714",
      labelMuted: "#757067",
      origWave: "#2563EB",
      censWave: "#16A34A",
      bandFill: "rgba(229, 72, 30, 0.14)",
      bandEdge: "rgba(229, 72, 30, 0.52)",
      badgeBg: "#E5481E",
      badgeText: "#FFFFFF",
      hoverLine: "rgba(24, 23, 20, 0.28)",
      playhead: "#181714",
      liveIdle: "rgba(24, 23, 20, 0.16)",
      liveVad: "#D97706",
      liveHit: "#E5481E",
      liveHitBand: "rgba(229, 72, 30, 0.16)",
      meterIdle: "rgba(24, 23, 20, 0.18)",
      meterReady: "#181714",
      meterRec: "#E5481E",
    };
  }

  function applyTheme(nextTheme) {
    state.theme = nextTheme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", state.theme);
    try {
      localStorage.setItem("bipin-theme", state.theme);
    } catch (_) {}

    const btn = $("themeToggleBtn");
    const icon = $("themeIcon");
    if (state.theme === "dark") {
      btn.setAttribute("aria-label", "Switch to light mode");
      icon.innerHTML =
        '<circle cx="12" cy="12" r="4"></circle>' +
        '<path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/>';
    } else {
      btn.setAttribute("aria-label", "Switch to dark mode");
      icon.innerHTML = '<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/>';
    }

    if (state.inputMode === "live") drawLiveWaveform();
    else if (state.results[state.inputMode]) drawResultWaveform();
    if (state.inputMode === "record") drawRecMeter(state.recLevel);
  }

  // ---- Kamus & Matching ----
  function getActiveTermsCount() {
    let count = 0;
    for (const cat of CATEGORIES) {
      if (cat.enabled) count += cat.words.length;
    }
    return count + state.blacklist.length;
  }

  function isTermActive(word, catKey) {
    const w = word.toLowerCase().trim();
    if (state.whitelist.some((safe) => safe.toLowerCase() === w)) return false;
    if (catKey === "custom_blacklist") {
      return state.blacklist.some((b) => b.toLowerCase() === w);
    }
    const cat = CATEGORIES.find((c) => c.key === catKey);
    if (cat) return cat.enabled;
    return state.blacklist.some((b) => b.toLowerCase() === w);
  }

  function matchTranscript(transcript) {
    const hits = [];
    for (const item of transcript) {
      if (!item.cat) continue;
      if (item.phrase && state.whitelist.some((w) => w.toLowerCase() === item.phrase.toLowerCase())) {
        continue;
      }
      const matchedName = item.matched || item.word;
      const score = item.score ?? 100.0;
      if (state.matcher === "Exact" && item.word.toLowerCase() !== matchedName.toLowerCase()) continue;
      if (state.matcher !== "Exact" && score < state.threshold) continue;
      if (!isTermActive(matchedName, item.cat)) continue;

      hits.push({
        timestamp: item.start,
        start: item.start,
        end: item.end,
        word: item.word,
        matched: matchedName,
        score,
        action: state.mode === "beep" ? "Beep 1000 Hz" : "Muted",
      });
    }
    return hits;
  }

  // ---- Audio Synthesis & WAV Encoding ----
  function synthesizeSpeechPcm(duration, transcript) {
    const n = Math.max(1, Math.floor(duration * SAMPLE_RATE));
    const pcm = new Float32Array(n);
    const words = transcript && transcript.length
      ? transcript
      : [{ start: 0.4, end: 0.9 }, { start: 1.2, end: 1.9 }, { start: 2.3, end: 2.9 }];

    for (const w of words) {
      const sIdx = Math.max(0, Math.floor(w.start * SAMPLE_RATE));
      const eIdx = Math.min(n, Math.floor(w.end * SAMPLE_RATE));
      const span = Math.max(1, eIdx - sIdx);
      for (let i = sIdx; i < eIdx; i++) {
        const local = (i - sIdx) / span;
        const env = Math.sin(Math.PI * local) * (0.65 + 0.35 * Math.sin(local * Math.PI * 6));
        const t = i / SAMPLE_RATE;
        const carrier = 0.45 * Math.sin(2 * Math.PI * 165 * t) + 0.25 * Math.sin(2 * Math.PI * 330 * t);
        const breath = 0.14 * ((Math.sin(i * 12.9898) * 43758.5453) % 1);
        pcm[i] = Math.max(-0.92, Math.min(0.92, env * (carrier + breath)));
      }
    }
    return pcm;
  }

  function applyCensorToPcm(originalPcm, hits, mode) {
    const out = new Float32Array(originalPcm);
    const fadeSamples = Math.floor(0.005 * SAMPLE_RATE);
    for (const hit of hits) {
      const sIdx = Math.max(0, Math.floor((hit.start - PADDING_SEC) * SAMPLE_RATE));
      const eIdx = Math.min(out.length, Math.floor((hit.end + PADDING_SEC) * SAMPLE_RATE));
      for (let i = sIdx; i < eIdx; i++) {
        const t = i / SAMPLE_RATE;
        const replacement = mode === "beep" ? 0.32 * Math.sin(2 * Math.PI * 1000 * t) : 0.0;
        let mix = 1.0;
        if (i - sIdx < fadeSamples) mix = (i - sIdx) / fadeSamples;
        else if (eIdx - i < fadeSamples) mix = (eIdx - i) / fadeSamples;
        out[i] = out[i] * (1 - mix) + replacement * mix;
      }
    }
    return out;
  }

  function pcmToWavBlob(pcm, sampleRate = SAMPLE_RATE) {
    const buffer = new ArrayBuffer(44 + pcm.length * 2);
    const view = new DataView(buffer);
    const writeStr = (off, s) => {
      for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
    };
    writeStr(0, "RIFF");
    view.setUint32(4, 36 + pcm.length * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, pcm.length * 2, true);
    let offset = 44;
    for (let i = 0; i < pcm.length; i++, offset += 2) {
      const clamped = Math.max(-1, Math.min(1, pcm[i]));
      view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7FFF, true);
    }
    return new Blob([buffer], { type: "audio/wav" });
  }

  function computeEnvelope(pcm, maxPoints = 640, sampleRate = SAMPLE_RATE) {
    const n = pcm.length;
    if (!n) return { t: [], lo: [], hi: [] };
    const bins = Math.max(1, Math.min(maxPoints, n));
    const binSize = Math.ceil(n / bins);
    const t = [];
    const lo = [];
    const hi = [];
    for (let b = 0; b < bins; b++) {
      const start = b * binSize;
      const end = Math.min(n, start + binSize);
      if (start >= n) break;
      let minV = 1;
      let maxV = -1;
      for (let i = start; i < end; i++) {
        const v = pcm[i];
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }
      t.push((start + (end - start) / 2) / sampleRate);
      lo.push(minV);
      hi.push(maxV);
    }
    return { t, lo, hi };
  }

  function playShortBeepFeedback() {
    try {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return;
      const ctx = new Ctx();
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.value = 1000;
      gain.gain.setValueAtTime(0.08, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.18);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + 0.19);
      setTimeout(() => ctx.close().catch(() => {}), 250);
    } catch (_) {}
  }

  // ---- Word Lists Drawer ----
  function renderCategories() {
    const root = $("categoryList");
    root.innerHTML = CATEGORIES.map((cat) => `
      <label class="check-row">
        <span class="check-left">
          <input type="checkbox" data-cat="${cat.key}" ${cat.enabled ? "checked" : ""} />
          <span>${escapeHtml(cat.label)}</span>
        </span>
        <span class="check-count">${cat.words.length}</span>
      </label>
    `).join("");

    root.querySelectorAll('input[type="checkbox"]').forEach((cb) => {
      cb.addEventListener("change", () => {
        const key = cb.getAttribute("data-cat");
        const target = CATEGORIES.find((c) => c.key === key);
        if (target) {
          target.enabled = cb.checked;
          updateWordCounts();
          updateActionBar();
        }
      });
    });
  }

  function renderWordList(items, containerEl, onRemove) {
    if (!items.length) {
      containerEl.innerHTML = '<p class="helper-note">No terms added yet.</p>';
      return;
    }
    containerEl.innerHTML = items.map((word, idx) => `
      <div class="word-row">
        <span>${escapeHtml(word)}</span>
        <button type="button" class="icon-btn" style="width:26px; height:26px;" data-rm="${idx}" aria-label="Remove ${escapeHtml(word)}">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round">
            <path d="M18 6 6 18M6 6l12 12"/>
          </svg>
        </button>
      </div>
    `).join("");

    containerEl.querySelectorAll("[data-rm]").forEach((btn) => {
      btn.addEventListener("click", () => onRemove(Number(btn.getAttribute("data-rm"))));
    });
  }

  function updateWordCounts() {
    $("tabBlackLabel").textContent = `Blacklist · ${state.blacklist.length}`;
    $("tabWhiteLabel").textContent = `Whitelist · ${state.whitelist.length}`;
    const totalTerms = getActiveTermsCount();
    $("kamusBadge").textContent = String(totalTerms);
    $("drawerFooter").innerHTML =
      `<strong>${totalTerms}</strong> active terms · <strong>${state.whitelist.length}</strong> safe words`;
  }

  function refreshWordLists() {
    renderWordList(state.blacklist, $("blacklistItems"), (idx) => {
      state.blacklist.splice(idx, 1);
      refreshWordLists();
      updateActionBar();
    });
    renderWordList(state.whitelist, $("whitelistItems"), (idx) => {
      state.whitelist.splice(idx, 1);
      refreshWordLists();
      updateActionBar();
    });
    updateWordCounts();
  }

  // ---- Engine & Deck Status ----
  function getEngineLabel() {
    return state.asr === "Faster-Whisper" ? `Whisper ${state.whisperSize}` : state.asr;
  }

  function getLangLabel() {
    if (state.lang === "id") return "Indonesian";
    if (state.lang === "en") return "English";
    return "Mixed";
  }

  function getEngineReadyState() {
    if (state.asr === "Deepgram" && !state.dgKey.trim()) {
      return { ready: false, msg: "Enter a Deepgram API key to enable" };
    }
    if (state.asr === "Vosk" && !state.voskPath.trim()) {
      return { ready: false, msg: "Enter a Vosk model folder" };
    }
    if (state.asr === "Vosk") return { ready: true, msg: "Offline Vosk model ready" };
    if (state.asr === "Deepgram") return { ready: true, msg: "Deepgram API ready for this session" };
    return { ready: true, msg: `Whisper ${state.whisperSize} / int8 on CPU ready` };
  }

  function getPresetSummary() {
    const matcherTxt = state.matcher === "Exact" ? "Exact" : `${state.matcher} ${state.threshold}%`;
    return `${getEngineLabel()} · ${matcherTxt} · ${state.delay.toFixed(1)}s`;
  }

  function updateEngineUi() {
    $("whisperAccBlock").style.display = state.asr === "Faster-Whisper" ? "flex" : "none";
    $("voskPathBlock").style.display = state.asr === "Vosk" ? "flex" : "none";
    $("deepgramKeyBlock").style.display = state.asr === "Deepgram" ? "flex" : "none";

    const eng = getEngineReadyState();
    $("engineStatusLine").innerHTML =
      `<span class="dot ${eng.ready ? "dot-green" : "dot-orange"}"></span><span>${escapeHtml(eng.msg)}</span>`;

    $("thresholdBlock").style.display = state.matcher === "Exact" ? "none" : "flex";
    $("thresholdVal").textContent = `${state.threshold}%`;
    $("delayVal").textContent = `${state.delay.toFixed(1)}s`;
    $("liveDelayBadge").textContent = `Buffer ${state.delay.toFixed(1)}s`;
    $("standbySpecs").innerHTML = `
      <span>${escapeHtml(getEngineLabel())}</span>
      <span>${escapeHtml(state.matcher === "Exact" ? "Exact" : `${state.matcher} ${state.threshold}%`)}</span>
      <span>Buffer ${state.delay.toFixed(1)}s</span>
    `;
    updateActionBar();
  }

  function updateActionBar() {
    const readyEl = $("readyStatus");
    const secBtn = $("secondaryActionBtn");
    const priBtn = $("primaryActionBtn");
    const eng = getEngineReadyState();
    const hasTerms = getActiveTermsCount() > 0;
    const preset = getPresetSummary();

    if (state.inputMode === "live") {
      secBtn.style.display = "none";
      priBtn.className = state.liveRunning ? "btn btn-signal" : "btn btn-dark";
      priBtn.textContent = state.liveRunning ? "Stop Live" : "Start Live Mic";
      priBtn.disabled = !eng.ready || !hasTerms;

      if (!eng.ready) {
        readyEl.innerHTML = `<span class="dot dot-orange"></span><span>${escapeHtml(eng.msg)}</span>`;
      } else if (!hasTerms) {
        readyEl.innerHTML = `<span class="dot dot-orange"></span><span>Enable at least one category in Word Lists</span>`;
      } else if (state.liveRunning) {
        readyEl.innerHTML = `<span class="dot dot-orange"></span><span>Live active · ${escapeHtml(preset)}</span>`;
      } else {
        readyEl.innerHTML = `<span class="dot dot-muted"></span><span>${escapeHtml(preset)}</span>`;
      }
      return;
    }

    secBtn.style.display = "inline-flex";
    secBtn.textContent = "Stop";
    secBtn.disabled = !state.isProcessing;

    priBtn.className = "btn btn-dark";
    priBtn.textContent = "Process Audio";

    const activeInput = state.inputs[state.inputMode];
    const canStart = eng.ready && hasTerms && Boolean(activeInput) && !state.isProcessing && !state.isRecording;
    priBtn.disabled = !canStart;

    if (!eng.ready) {
      readyEl.innerHTML = `<span class="dot dot-orange"></span><span>ASR engine not ready</span>`;
    } else if (!hasTerms) {
      readyEl.innerHTML = `<span class="dot dot-orange"></span><span>Enable a category in Word Lists</span>`;
    } else if (activeInput) {
      readyEl.innerHTML =
        `<span class="dot dot-green"></span><span>${escapeHtml(activeInput.name)} · ${escapeHtml(preset)}</span>`;
    } else {
      readyEl.innerHTML = `<span class="dot dot-muted"></span><span>${escapeHtml(preset)}</span>`;
    }
  }

  function renderActiveViews() {
    const standbyEl = $("monitorStandby");
    const resultEl = $("monitorResult");
    const liveEl = $("monitorLive");
    const logBay = $("logBay");

    if (state.inputMode === "live") {
      standbyEl.style.display = "none";
      resultEl.style.display = "none";
      liveEl.style.display = "flex";
      renderLiveTelemetry();
      renderLiveLog();
      drawLiveWaveform();
      return;
    }

    liveEl.style.display = "none";
    const res = state.results[state.inputMode];
    if (!res) {
      resultEl.style.display = "none";
      standbyEl.style.display = "flex";
      logBay.style.display = "none";
      if (state.inputMode === "record") {
        $("standbyHeadline").textContent = "Press the microphone button to record a test phrase";
        $("standbyCopy").textContent = "Once stopped, click Process Audio to filter restricted words and inspect the waveform.";
      } else {
        $("standbyHeadline").textContent = "Select an audio file to inspect signal filtering";
        $("standbyCopy").textContent = "Once processed, this monitor shows original vs. censored waveforms, an A/B audio player, and the detected word log.";
      }
    } else {
      standbyEl.style.display = "none";
      resultEl.style.display = "flex";
      mountResultMonitor(res);
    }
  }

  // ---- Input: Upload File ----
  function renderSelectedFileChip() {
    const chip = $("selectedFileChip");
    const hint = $("dropHint");
    const inp = state.inputs.file;
    if (!inp) {
      chip.style.display = "none";
      chip.innerHTML = "";
      hint.style.display = "inline";
      return;
    }
    hint.style.display = "none";
    chip.style.display = "inline-flex";
    chip.innerHTML = `
      <span class="file-chip">
        <span>${escapeHtml(inp.name)}</span>
        <span class="mono" style="color:var(--ink-muted); font-size:11.5px;">${escapeHtml(inp.sizeLabel)}</span>
        <button type="button" class="icon-btn" style="width:22px; height:22px; border:none; background:transparent;" id="clearFileBtn" aria-label="Remove file">
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round">
            <path d="M18 6 6 18M6 6l12 12"/>
          </svg>
        </button>
      </span>
    `;
    $("clearFileBtn").addEventListener("click", () => {
      state.inputs.file = null;
      $("fileInput").value = "";
      renderSelectedFileChip();
      updateActionBar();
    });
  }

  async function handleRealFile(file) {
    if (!file) return;
    const sizeKb = file.size >= 1024 * 1024
      ? `${(file.size / (1024 * 1024)).toFixed(1)} MB`
      : `${Math.max(1, Math.round(file.size / 1024))} KB`;

    let duration = 8.4;
    let pcm = null;
    try {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (Ctx) {
        const ctx = new Ctx();
        const arrBuf = await file.arrayBuffer();
        const audioBuf = await ctx.decodeAudioData(arrBuf);
        duration = Math.max(1.0, audioBuf.duration);
        const raw = audioBuf.getChannelData(0);
        const outLen = Math.floor(duration * SAMPLE_RATE);
        pcm = new Float32Array(outLen);
        const ratio = raw.length / outLen;
        for (let i = 0; i < outLen; i++) {
          pcm[i] = raw[Math.min(raw.length - 1, Math.floor(i * ratio))];
        }
        ctx.close().catch(() => {});
      }
    } catch (_) {}

    const baseWords = state.lang === "en"
      ? [
          { word: "fuck", start: duration * 0.28, end: duration * 0.33, cat: "en_gaming" },
          { word: "shit", start: duration * 0.62, end: duration * 0.67, cat: "en_gaming" },
        ]
      : [
          { word: "anjing", start: duration * 0.30, end: duration * 0.36, cat: "id_umum" },
          { word: "kompetitor", start: duration * 0.68, end: duration * 0.74, cat: "custom_blacklist" },
        ];
    if (!pcm) pcm = synthesizeSpeechPcm(duration, baseWords);

    state.inputs.file = { name: file.name, sizeLabel: sizeKb, duration, pcm, transcript: baseWords };
    renderSelectedFileChip();
    updateActionBar();
  }

  // ---- Input: Record Voice ----
  function drawRecMeter(level) {
    const canvas = $("recMeterCanvas");
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);

    const cTheme = getCanvasTheme();
    const W = rect.width;
    const H = rect.height;
    ctx.clearRect(0, 0, W, H);
    const bars = Math.max(24, Math.floor(W / 8));
    const step = W / bars;
    const now = performance.now() * 0.006;

    for (let i = 0; i < bars; i++) {
      const env = state.isRecording
        ? Math.max(0.12, Math.min(1, level * (0.55 + 0.45 * Math.sin(now + i * 0.65))))
        : (state.inputs.record ? 0.22 + 0.38 * Math.abs(Math.sin(i * 0.7)) : 0.10);
      const bh = Math.max(3, env * (H - 6));
      const x = i * step + step * 0.25;
      const y = (H - bh) / 2;
      ctx.fillStyle = state.isRecording
        ? cTheme.meterRec
        : (state.inputs.record ? cTheme.meterReady : cTheme.meterIdle);
      ctx.beginPath();
      ctx.roundRect(x, y, Math.max(2, step * 0.48), bh, 2);
      ctx.fill();
    }
  }

  async function toggleRecording() {
    if (state.isRecording) {
      stopRecording();
      return;
    }
    state.isRecording = true;
    state.recStartAt = performance.now();
    state.recChunks = [];
    $("recToggleBtn").classList.add("is-recording");
    $("recIcon").innerHTML = '<rect x="6" y="6" width="12" height="12" rx="2" fill="currentColor"></rect>';

    try {
      if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
        state.recStream = await navigator.mediaDevices.getUserMedia({ audio: true });
        const Ctx = window.AudioContext || window.webkitAudioContext;
        state.recAudioCtx = new Ctx();
        const src = state.recAudioCtx.createMediaStreamSource(state.recStream);
        const proc = state.recAudioCtx.createScriptProcessor(2048, 1, 1);
        proc.onaudioprocess = (ev) => {
          if (!state.isRecording) return;
          const ch = ev.inputBuffer.getChannelData(0);
          state.recChunks.push(new Float32Array(ch));
          let sum = 0;
          for (let i = 0; i < ch.length; i++) sum += ch[i] * ch[i];
          state.recLevel = Math.min(1, Math.sqrt(sum / ch.length) * 6);
        };
        src.connect(proc);
        proc.connect(state.recAudioCtx.destination);
      }
    } catch (_) {}

    state.recTimerId = setInterval(() => {
      const elapsed = (performance.now() - state.recStartAt) / 1000;
      $("recTimer").textContent = fmtClockShort(elapsed);
      if (!state.recStream) {
        state.recLevel = 0.25 + 0.55 * Math.abs(Math.sin(elapsed * 4.5));
      }
    }, 100);

    const tickMeter = () => {
      drawRecMeter(state.recLevel);
      if (state.isRecording) state.recRafId = requestAnimationFrame(tickMeter);
    };
    state.recRafId = requestAnimationFrame(tickMeter);
    updateActionBar();
  }

  function stopRecording() {
    state.isRecording = false;
    clearInterval(state.recTimerId);
    cancelAnimationFrame(state.recRafId);
    $("recToggleBtn").classList.remove("is-recording");
    $("recIcon").innerHTML =
      '<path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="22"/>';

    const elapsed = Math.max(2.4, (performance.now() - state.recStartAt) / 1000);
    let pcm = null;
    if (state.recChunks.length && state.recAudioCtx) {
      const total = state.recChunks.reduce((acc, c) => acc + c.length, 0);
      const raw = new Float32Array(total);
      let pos = 0;
      for (const c of state.recChunks) {
        raw.set(c, pos);
        pos += c.length;
      }
      const outLen = Math.max(SAMPLE_RATE, Math.floor((raw.length / state.recAudioCtx.sampleRate) * SAMPLE_RATE));
      pcm = new Float32Array(outLen);
      const ratio = raw.length / outLen;
      for (let i = 0; i < outLen; i++) {
        pcm[i] = raw[Math.min(raw.length - 1, Math.floor(i * ratio))];
      }
    }
    if (state.recStream) {
      state.recStream.getTracks().forEach((t) => t.stop());
      state.recStream = null;
    }
    if (state.recAudioCtx) {
      state.recAudioCtx.close().catch(() => {});
      state.recAudioCtx = null;
    }

    const transcript = state.lang === "en"
      ? [{ word: "fuck", start: elapsed * 0.48, end: elapsed * 0.58, cat: "en_gaming" }]
      : [{ word: "goblok", start: elapsed * 0.45, end: elapsed * 0.56, cat: "id_umum" }];
    if (!pcm) pcm = synthesizeSpeechPcm(elapsed, transcript);

    state.inputs.record = {
      name: "test_recording.wav",
      sizeLabel: `${elapsed.toFixed(1)}s`,
      duration: elapsed,
      pcm,
      transcript,
    };
    drawRecMeter(0);
    updateActionBar();
  }

  // ---- Processing Runner ----
  function runAnalysis() {
    const mode = state.inputMode;
    const inp = state.inputs[mode];
    if (!inp || state.isProcessing) return;

    state.isProcessing = true;
    state.cancelProcessing = false;
    updateActionBar();

    const pWrap = $("progressWrap");
    const pText = $("progressText");
    const pPct = $("progressPct");
    const pFill = $("progressFill");
    pWrap.classList.add("is-visible");

    const totalMs = state.speed === "realtime" ? Math.min(3400, inp.duration * 400) : 850;
    const startAt = performance.now();
    const hits = matchTranscript(inp.transcript);

    const step = () => {
      if (state.cancelProcessing) {
        state.isProcessing = false;
        pWrap.classList.remove("is-visible");
        updateActionBar();
        return;
      }
      const frac = Math.min(1, (performance.now() - startAt) / totalMs);
      const tCur = frac * inp.duration;
      const doneHits = hits.filter((h) => h.start <= tCur).length;
      pText.textContent = `Processing ${tCur.toFixed(1)} / ${inp.duration.toFixed(1)}s · ${doneHits} censored`;
      pPct.textContent = `${Math.round(frac * 100)}%`;
      pFill.style.width = `${(frac * 100).toFixed(1)}%`;

      if (frac < 1) {
        requestAnimationFrame(step);
        return;
      }

      const meanMs = state.whisperSize === "base" ? 740 : 482;
      const rtf = Number((meanMs / 1000).toFixed(2));
      const censPcm = applyCensorToPcm(inp.pcm, hits, state.mode);

      state.results[mode] = {
        fileName: inp.name,
        duration: inp.duration,
        meanMs,
        rtf,
        delay: state.delay,
        mode: state.mode,
        engineLabel: `${getEngineLabel()} · ${getLangLabel()}`,
        matcher: state.matcher,
        threshold: state.threshold,
        hits,
        origEnv: computeEnvelope(inp.pcm),
        censEnv: computeEnvelope(censPcm),
        origBlob: pcmToWavBlob(inp.pcm),
        censBlob: pcmToWavBlob(censPcm),
      };

      state.isProcessing = false;
      pWrap.classList.remove("is-visible");
      updateActionBar();
      renderActiveViews();
    };

    requestAnimationFrame(step);
  }

  // ---- Result Monitor & A/B Player ----
  function teardownAudio() {
    cancelAnimationFrame(state.playRafId);
    state.isPlaying = false;
    state.currentTime = 0;
    state.activeRowIdx = -1;
    if (state.audioOrig) state.audioOrig.pause();
    if (state.audioCens) state.audioCens.pause();
    if (state.audioOrigUrl) URL.revokeObjectURL(state.audioOrigUrl);
    if (state.audioCensUrl) URL.revokeObjectURL(state.audioCensUrl);
    state.audioOrig = null;
    state.audioCens = null;
    state.audioOrigUrl = null;
    state.audioCensUrl = null;
  }

  function mountResultMonitor(res) {
    teardownAudio();
    state.activeTrack = "cens";
    state.audioOrigUrl = URL.createObjectURL(res.origBlob);
    state.audioCensUrl = URL.createObjectURL(res.censBlob);
    state.audioOrig = new Audio(state.audioOrigUrl);
    state.audioCens = new Audio(state.audioCensUrl);

    const onEnded = () => {
      state.isPlaying = false;
      state.currentTime = 0;
      updatePlayBtnUi();
      drawResultWaveform();
    };
    state.audioOrig.addEventListener("ended", onEnded);
    state.audioCens.addEventListener("ended", onEnded);

    const count = res.hits.length;
    const safe = res.rtf < 1.0;

    $("resultStatusBadge").innerHTML = `
      <span class="dot ${count ? "dot-orange" : "dot-green"}"></span>
      <span>${count ? `${count} word${count === 1 ? "" : "s"} censored` : "No profanity detected"}</span>
    `;

    $("resultInlineMetrics").innerHTML = `
      <span>Latency <strong>${res.meanMs} ms</strong> (${safe ? "Safe" : "Slow"} · RTF ${res.rtf.toFixed(2)})</span>
      <span>Buffer <strong>${res.delay.toFixed(1)}s</strong></span>
      <span>Duration <strong>${res.duration.toFixed(1)}s</strong></span>
    `;

    $("totTimeLabel").textContent = fmtTimeLong(res.duration);
    $("curTimeLabel").textContent = fmtTimeLong(0);
    $("abCensBtn").classList.add("is-active");
    $("abOrigBtn").classList.remove("is-active");
    updatePlayBtnUi();

    const logBay = $("logBay");
    const logBox = $("logTableContainer");
    logBay.style.display = "flex";
    $("logBayTitle").textContent = `Censored word log · ${res.fileName}`;
    const matcherLabel = res.matcher === "Exact" ? "Exact" : `${res.matcher} ${res.threshold}%`;
    $("logBayMeta").textContent = `${res.engineLabel} · ${matcherLabel} · ${res.mode === "beep" ? "Beep 1000 Hz" : "Mute"}`;

    if (!count) {
      logBox.innerHTML =
        '<div class="empty-log"><span class="dot dot-green"></span>No restricted words detected in this recording.</div>';
    } else {
      const rowsHtml = res.hits.map((h, idx) => `
        <tr data-seek="${Math.max(0, h.start - PADDING_SEC - 0.35).toFixed(3)}" title="Click to jump to ${h.timestamp.toFixed(2)}s">
          <td class="mono" style="color:var(--ink-secondary);">${h.timestamp.toFixed(2)}s</td>
          <td><span class="word-hit"><span class="hit-idx">${idx + 1}</span><span>${escapeHtml(h.word)}</span></span></td>
          <td style="color:var(--ink-secondary);">${escapeHtml(h.matched)}</td>
          <td class="td-num">${h.score.toFixed(1)}%</td>
          <td><span class="action-tag">${escapeHtml(h.action)}</span></td>
        </tr>
      `).join("");

      logBox.innerHTML = `
        <div class="log-scroll">
          <table class="log-table">
            <thead>
              <tr>
                <th style="width:92px;">Time</th>
                <th>Detected word</th>
                <th>Matched term</th>
                <th class="num" style="width:104px;">Similarity</th>
                <th style="width:144px;">Action</th>
              </tr>
            </thead>
            <tbody>${rowsHtml}</tbody>
          </table>
        </div>
      `;

      logBox.querySelectorAll("tbody tr").forEach((tr) => {
        tr.addEventListener("click", () => {
          seekAudioTo(parseFloat(tr.getAttribute("data-seek") || "0"), true);
        });
      });
    }

    drawResultWaveform();
  }

  function getActiveAudio() {
    return state.activeTrack === "cens" ? state.audioCens : state.audioOrig;
  }

  function updatePlayBtnUi() {
    const label = $("playLabel");
    const icon = $("playIcon");
    if (state.isPlaying) {
      label.textContent = "Pause";
      icon.innerHTML = '<rect x="6" y="4" width="4" height="16"></rect><rect x="14" y="4" width="4" height="16"></rect>';
    } else {
      label.textContent = "Play";
      icon.innerHTML = '<polygon points="6,4 20,12 6,20"></polygon>';
    }
  }

  function highlightActiveLogRow(t) {
    const res = state.results[state.inputMode];
    if (!res) return;
    let match = -1;
    for (let i = 0; i < res.hits.length; i++) {
      const h = res.hits[i];
      if (t >= h.start - PADDING_SEC && t <= h.end + PADDING_SEC) {
        match = i;
        break;
      }
    }
    if (match !== state.activeRowIdx) {
      state.activeRowIdx = match;
      $("logTableContainer").querySelectorAll("tbody tr").forEach((tr, idx) => {
        tr.classList.toggle("is-active", idx === state.activeRowIdx);
      });
    }
  }

  function playbackLoop() {
    const aud = getActiveAudio();
    if (aud && state.isPlaying) state.currentTime = aud.currentTime || 0;
    $("curTimeLabel").textContent = fmtTimeLong(state.currentTime);
    highlightActiveLogRow(state.currentTime);
    drawResultWaveform();
    if (state.isPlaying) state.playRafId = requestAnimationFrame(playbackLoop);
    else state.playRafId = null;
  }

  function togglePlay() {
    const aud = getActiveAudio();
    const res = state.results[state.inputMode];
    if (!aud || !res) return;
    if (state.isPlaying) {
      aud.pause();
      state.isPlaying = false;
      updatePlayBtnUi();
      drawResultWaveform();
    } else {
      aud.currentTime = Math.min(state.currentTime, res.duration);
      aud.play().then(() => {
        state.isPlaying = true;
        updatePlayBtnUi();
        if (!state.playRafId) state.playRafId = requestAnimationFrame(playbackLoop);
      }).catch(() => {});
    }
  }

  function switchAbTrack(nextTrack) {
    if (nextTrack === state.activeTrack) return;
    const prev = getActiveAudio();
    const wasPlaying = state.isPlaying;
    if (prev) {
      state.currentTime = prev.currentTime || state.currentTime;
      prev.pause();
    }
    state.activeTrack = nextTrack;
    $("abCensBtn").classList.toggle("is-active", nextTrack === "cens");
    $("abOrigBtn").classList.toggle("is-active", nextTrack === "orig");
    $("abCensBtn").setAttribute("aria-selected", nextTrack === "cens" ? "true" : "false");
    $("abOrigBtn").setAttribute("aria-selected", nextTrack === "orig" ? "true" : "false");

    const nextAud = getActiveAudio();
    const res = state.results[state.inputMode];
    if (nextAud && res) {
      nextAud.currentTime = Math.min(state.currentTime, res.duration);
      if (wasPlaying) {
        nextAud.play().then(() => {
          if (!state.playRafId) state.playRafId = requestAnimationFrame(playbackLoop);
        }).catch(() => {});
      }
    }
    drawResultWaveform();
  }

  function seekAudioTo(sec, autoPlay = false) {
    const res = state.results[state.inputMode];
    if (!res) return;
    state.currentTime = Math.max(0, Math.min(sec, res.duration));
    if (state.audioOrig) state.audioOrig.currentTime = state.currentTime;
    if (state.audioCens) state.audioCens.currentTime = state.currentTime;
    $("curTimeLabel").textContent = fmtTimeLong(state.currentTime);
    highlightActiveLogRow(state.currentTime);
    drawResultWaveform();
    if (autoPlay && !state.isPlaying) togglePlay();
  }

  function drawResultWaveform() {
    const res = state.results[state.inputMode];
    if (!res) return;
    const canvas = $("waveCanvas");
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = Math.round(rect.width * dpr);
    const ch = Math.round(rect.height * dpr);
    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
    }

    const cTheme = getCanvasTheme();
    const ctx = canvas.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);
    const W = rect.width;
    const H = rect.height;
    ctx.clearRect(0, 0, W, H);

    const padL = 8;
    const padR = 8;
    const padT = 18;
    const axisH = 18;
    const trackGap = 14;
    const usableW = W - padL - padR;
    const trackH = (H - padT - axisH - trackGap) / 2;
    const dur = Math.max(0.1, res.duration);
    const xForTime = (t) => padL + (t / dur) * usableW;

    const approxTicks = Math.max(3, Math.floor(usableW / 90));
    const rawStep = dur / approxTicks;
    const step = [0.5, 1, 2, 5, 10, 15, 30].find((s) => s >= rawStep) || Math.ceil(rawStep);
    ctx.font = '400 11px "IBM Plex Mono", ui-monospace, monospace';
    ctx.textBaseline = "middle";

    for (let tt = 0; tt <= dur + 0.001; tt += step) {
      const x = Math.round(xForTime(tt)) + 0.5;
      ctx.strokeStyle = cTheme.grid;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, H - axisH);
      ctx.stroke();

      ctx.fillStyle = cTheme.tickText;
      ctx.textAlign = tt === 0 ? "left" : (tt + step > dur ? "right" : "center");
      ctx.fillText(tt.toFixed(step < 1 ? 1 : 0) + "s", x, H - axisH / 2 + 2);
    }

    res.hits.forEach((h, idx) => {
      const x1 = xForTime(Math.max(0, h.start - PADDING_SEC));
      const x2 = Math.max(x1 + 2, xForTime(Math.min(dur, h.end + PADDING_SEC)));
      ctx.fillStyle = cTheme.bandFill;
      ctx.fillRect(x1, padT, x2 - x1, H - padT - axisH);

      ctx.strokeStyle = cTheme.bandEdge;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(Math.round(x1) + 0.5, padT);
      ctx.lineTo(Math.round(x1) + 0.5, H - axisH);
      ctx.moveTo(Math.round(x2) + 0.5, padT);
      ctx.lineTo(Math.round(x2) + 0.5, H - axisH);
      ctx.stroke();

      const bw = 16;
      const bx = Math.min(Math.max((x1 + x2) / 2 - bw / 2, padL), W - padR - bw);
      ctx.fillStyle = cTheme.badgeBg;
      ctx.beginPath();
      ctx.roundRect(bx, 1, bw, 14, 4);
      ctx.fill();
      ctx.fillStyle = cTheme.badgeText;
      ctx.font = '500 10px "IBM Plex Mono", ui-monospace, monospace';
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(String(idx + 1), bx + bw / 2, 8.5);
    });

    const tracks = [
      { key: "orig", label: "Original", env: res.origEnv, color: cTheme.origWave, top: padT },
      { key: "cens", label: "Censored", env: res.censEnv, color: cTheme.censWave, top: padT + trackH + trackGap },
    ];

    for (const tr of tracks) {
      const midY = tr.top + trackH / 2;
      const amp = trackH * 0.46;
      const active = state.activeTrack === tr.key;

      ctx.strokeStyle = cTheme.baseline;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, Math.round(midY) + 0.5);
      ctx.lineTo(W - padR, Math.round(midY) + 0.5);
      ctx.stroke();

      ctx.font = '500 11px "IBM Plex Sans", sans-serif';
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillStyle = active ? cTheme.labelActive : cTheme.labelMuted;
      ctx.fillText(tr.label, padL + 2, tr.top + 2);

      const { t, lo, hi } = tr.env;
      if (t.length > 1) {
        ctx.save();
        ctx.globalAlpha = active ? 0.90 : 0.36;
        ctx.fillStyle = tr.color;
        ctx.strokeStyle = tr.color;
        ctx.lineWidth = 0.8;
        ctx.beginPath();
        for (let i = 0; i < t.length; i++) {
          const x = xForTime(t[i]);
          const y = midY - hi[i] * amp;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        for (let i = t.length - 1; i >= 0; i--) {
          ctx.lineTo(xForTime(t[i]), midY - lo[i] * amp);
        }
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }
    }

    if (state.hoverTime !== null) {
      const hx = Math.round(xForTime(state.hoverTime)) + 0.5;
      ctx.strokeStyle = cTheme.hoverLine;
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(hx, padT);
      ctx.lineTo(hx, H - axisH);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    if (state.currentTime > 0 || state.isPlaying) {
      const px = Math.round(xForTime(state.currentTime)) + 0.5;
      ctx.strokeStyle = cTheme.playhead;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(px, padT - 2);
      ctx.lineTo(px, H - axisH);
      ctx.stroke();

      ctx.fillStyle = cTheme.playhead;
      ctx.beginPath();
      ctx.moveTo(px - 4, padT - 2);
      ctx.lineTo(px + 4, padT - 2);
      ctx.lineTo(px, padT + 4);
      ctx.closePath();
      ctx.fill();
    }

    ctx.restore();
  }

  // ---- Simple Live Mic ----
  function renderLiveTelemetry() {
    const dot = $("liveStatusDot");
    const text = $("liveStatusText");
    const map = {
      Standby: "dot-muted",
      Listening: "dot-green",
      "Speech Detected": "dot-amber",
      Censored: "dot-orange",
    };
    dot.className = `dot ${map[state.liveStatus] || "dot-muted"}`;
    text.textContent = state.liveStatus;

    const elapsed = state.liveRunning ? (performance.now() - state.liveStartAt) / 1000 : 0;
    const lat = state.liveLatencyMs;
    const rtf = lat ? (lat / 1000).toFixed(2) : "0.00";
    $("liveInlineMetrics").innerHTML = `
      <span>${fmtClockShort(elapsed)}</span>
      <span>Latency <strong>${lat} ms</strong>${lat ? ` (RTF ${rtf})` : ""}</span>
      <span><strong>${state.liveHits.length}</strong> censored</span>
      <span>Buffer <strong>${state.delay.toFixed(1)}s</strong></span>
    `;
  }

  function renderLiveLog() {
    const logBay = $("logBay");
    const logBox = $("logTableContainer");
    logBay.style.display = "flex";
    $("logBayTitle").textContent = "Live censorship log";
    $("logBayMeta").textContent = `${getEngineLabel()} · ${state.mode === "beep" ? "Beep 1000 Hz" : "Mute"}`;

    if (!state.liveHits.length) {
      logBox.innerHTML =
        '<div class="empty-log"><span class="dot dot-muted"></span>No words censored during this Live Mic session yet.</div>';
      return;
    }

    const rows = state.liveHits.slice().reverse().map((h) => `
      <tr>
        <td class="mono" style="color:var(--ink-secondary);">${h.timestamp.toFixed(1)}s</td>
        <td><span class="word-hit"><span class="hit-idx">${h.index}</span><span>${escapeHtml(h.word)}</span></span></td>
        <td style="color:var(--ink-secondary);">${escapeHtml(h.matched)}</td>
        <td class="td-num">${h.score.toFixed(1)}%</td>
        <td><span class="action-tag">${escapeHtml(h.action)}</span></td>
      </tr>
    `).join("");

    logBox.innerHTML = `
      <div class="log-scroll">
        <table class="log-table">
          <thead>
            <tr>
              <th style="width:92px;">Time</th>
              <th>Detected word</th>
              <th>Matched term</th>
              <th class="num" style="width:104px;">Similarity</th>
              <th style="width:144px;">Action</th>
            </tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
    `;
  }

  function drawLiveWaveform() {
    const canvas = $("liveCanvas");
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = Math.round(rect.width * dpr);
    const ch = Math.round(rect.height * dpr);
    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
    }

    const cTheme = getCanvasTheme();
    const ctx = canvas.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);
    const W = rect.width;
    const H = rect.height;
    ctx.clearRect(0, 0, W, H);

    const midY = H / 2;
    ctx.strokeStyle = cTheme.baseline;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, Math.round(midY) + 0.5);
    ctx.lineTo(W, Math.round(midY) + 0.5);
    ctx.stroke();

    const len = state.liveSamples.length;
    const step = W / len;
    const amp = H * 0.42;

    for (let i = 0; i < len; i++) {
      const x = i * step;
      const v = state.liveSamples[i];
      const bh = Math.max(2, v * amp * 2);
      const y = midY - bh / 2;

      if (state.liveHitFlags[i]) {
        ctx.fillStyle = cTheme.liveHitBand;
        ctx.fillRect(x, 6, Math.max(2, step), H - 12);
        ctx.fillStyle = cTheme.liveHit;
      } else if (state.liveVadFlags[i]) {
        ctx.fillStyle = cTheme.liveVad;
      } else {
        ctx.fillStyle = state.liveRunning ? cTheme.origWave : cTheme.liveIdle;
      }
      ctx.fillRect(x + 0.5, y, Math.max(1.5, step - 1.5), bh);
    }

    ctx.restore();
  }

  function pushLiveSample(level, vadActive, hitActive) {
    state.liveSamples.copyWithin(0, 1);
    state.liveVadFlags.copyWithin(0, 1);
    state.liveHitFlags.copyWithin(0, 1);
    const last = state.liveSamples.length - 1;
    state.liveSamples[last] = Math.max(0.03, Math.min(1, level));
    state.liveVadFlags[last] = vadActive ? 1 : 0;
    state.liveHitFlags[last] = hitActive ? 1 : 0;
  }

  function triggerSimulatedLiveHit() {
    if (!state.liveRunning) startLiveMic();
    const candidate = LIVE_TEST_PHRASES[state.livePhraseIdx % LIVE_TEST_PHRASES.length];
    state.livePhraseIdx += 1;

    const nowSec = Math.max(0.4, (performance.now() - state.liveStartAt) / 1000);
    const allowed = isTermActive(candidate.matched, candidate.cat);
    const hitAction = state.mode === "beep" ? "Beep 1000 Hz" : "Muted";

    state.liveStatus = allowed ? "Censored" : "Speech Detected";
    state.liveStatusHoldUntil = performance.now() + 1400;
    state.liveLatencyMs = state.whisperSize === "base" ? 610 : 415;

    for (let k = 0; k < 5; k++) pushLiveSample(0.75 - k * 0.08, !allowed, allowed);

    if (allowed) {
      state.liveHits.push({
        index: state.liveHits.length + 1,
        timestamp: nowSec,
        word: candidate.word,
        matched: candidate.matched,
        score: candidate.score,
        action: hitAction,
      });
      if (state.mode === "beep") playShortBeepFeedback();
      renderLiveLog();
    }
    renderLiveTelemetry();
    drawLiveWaveform();
  }

  async function startLiveMic() {
    if (state.liveRunning) return;
    state.liveRunning = true;
    state.liveStartAt = performance.now();
    state.liveStatus = "Listening";
    state.liveLatencyMs = 0;
    state.liveUseRealMic = false;
    state.liveSamples.fill(0.03);
    state.liveVadFlags.fill(0);
    state.liveHitFlags.fill(0);

    try {
      if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        if (!state.liveRunning) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        state.liveStream = stream;
        const Ctx = window.AudioContext || window.webkitAudioContext;
        state.liveAudioCtx = new Ctx();
        const src = state.liveAudioCtx.createMediaStreamSource(stream);
        state.liveAnalyser = state.liveAudioCtx.createAnalyser();
        state.liveAnalyser.fftSize = 256;
        src.connect(state.liveAnalyser);
        state.liveUseRealMic = true;
        $("micStatusText").textContent = "Browser microphone connected — capturing live input";
      }
    } catch (_) {
      $("micStatusText").textContent = "Microphone access unavailable — using simulated live signal";
    }

    const buf = new Uint8Array(128);
    state.liveTickId = setInterval(() => {
      if (!state.liveRunning) return;
      let level = 0.06;
      if (state.liveUseRealMic && state.liveAnalyser) {
        state.liveAnalyser.getByteTimeDomainData(buf);
        let sum = 0;
        for (let i = 0; i < buf.length; i++) {
          const v = (buf[i] - 128) / 128;
          sum += v * v;
        }
        level = Math.min(1, Math.sqrt(sum / buf.length) * 4.5);
      } else {
        const t = (performance.now() - state.liveStartAt) / 1000;
        const speechWave = Math.sin(t * 1.9) > 0.35;
        level = speechWave ? 0.32 + 0.38 * Math.abs(Math.sin(t * 7.5)) : 0.05 + 0.04 * Math.random();
      }

      const now = performance.now();
      const vad = level > 0.22;
      if (now > state.liveStatusHoldUntil) {
        state.liveStatus = vad ? "Speech Detected" : "Listening";
        if (vad && state.liveLatencyMs === 0) {
          state.liveLatencyMs = state.whisperSize === "base" ? 590 : 395;
        }
      }
      pushLiveSample(level, vad && state.liveStatus !== "Censored", state.liveStatus === "Censored");
      renderLiveTelemetry();
      drawLiveWaveform();
    }, 65);

    updateActionBar();
    renderActiveViews();
  }

  function stopLiveMic() {
    state.liveRunning = false;
    clearInterval(state.liveTickId);
    state.liveStatus = "Standby";
    if (state.liveStream) {
      state.liveStream.getTracks().forEach((t) => t.stop());
      state.liveStream = null;
    }
    if (state.liveAudioCtx) {
      state.liveAudioCtx.close().catch(() => {});
      state.liveAudioCtx = null;
    }
    state.liveAnalyser = null;
    $("micStatusText").textContent = "Ready to capture microphone input";
    updateActionBar();
    renderLiveTelemetry();
    drawLiveWaveform();
  }

  // ---- Controls & Wiring ----
  function setSegValue(segKey, val) {
    state[segKey] = val;
    document.querySelectorAll(`.seg-group[data-seg="${segKey}"] .seg-btn`).forEach((btn) => {
      btn.classList.toggle("is-active", btn.getAttribute("data-val") === val);
    });
  }

  function bindEvents() {
    $("themeToggleBtn").addEventListener("click", () => {
      applyTheme(state.theme === "light" ? "dark" : "light");
    });

    const openKamus = () => {
      $("kamusDrawer").classList.add("is-open");
      $("drawerBackdrop").classList.add("is-open");
      $("kamusDrawer").setAttribute("aria-hidden", "false");
    };
    const closeKamus = () => {
      $("kamusDrawer").classList.remove("is-open");
      $("drawerBackdrop").classList.remove("is-open");
      $("kamusDrawer").setAttribute("aria-hidden", "true");
    };
    $("openKamusBtn").addEventListener("click", openKamus);
    $("closeKamusBtn").addEventListener("click", closeKamus);
    $("drawerBackdrop").addEventListener("click", closeKamus);

    document.querySelectorAll(".seg-group").forEach((grp) => {
      const segKey = grp.getAttribute("data-seg");
      grp.querySelectorAll(".seg-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          setSegValue(segKey, btn.getAttribute("data-val"));
          updateEngineUi();
        });
      });
    });

    document.querySelectorAll(".sub-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        const key = tab.getAttribute("data-subtab");
        document.querySelectorAll(".sub-tab").forEach((t) => {
          const on = t === tab;
          t.classList.toggle("is-active", on);
          t.setAttribute("aria-selected", on ? "true" : "false");
        });
        document.querySelectorAll(".tab-pane").forEach((p) => {
          p.classList.toggle("is-active", p.id === `pane-${key}`);
        });
      });
    });

    $("formBlacklist").addEventListener("submit", (e) => {
      e.preventDefault();
      const val = $("inputBlacklist").value.trim().toLowerCase();
      if (val && !state.blacklist.includes(val)) {
        state.blacklist.push(val);
        refreshWordLists();
        updateActionBar();
      }
      $("inputBlacklist").value = "";
    });

    $("formWhitelist").addEventListener("submit", (e) => {
      e.preventDefault();
      const val = $("inputWhitelist").value.trim().toLowerCase();
      if (val && !state.whitelist.includes(val)) {
        state.whitelist.push(val);
        refreshWordLists();
        updateActionBar();
      }
      $("inputWhitelist").value = "";
    });

    const popBtn = $("popoverToggleBtn");
    const popPanel = $("advPopover");
    const setPopoverOpen = (open) => {
      popPanel.classList.toggle("is-open", open);
      popBtn.setAttribute("aria-expanded", open ? "true" : "false");
    };
    popBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      setPopoverOpen(!popPanel.classList.contains("is-open"));
    });
    document.addEventListener("click", (e) => {
      if (popPanel.classList.contains("is-open") && !popPanel.contains(e.target) && e.target !== popBtn) {
        setPopoverOpen(false);
      }
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        if (popPanel.classList.contains("is-open")) setPopoverOpen(false);
        if ($("kamusDrawer").classList.contains("is-open")) closeKamus();
      }
      if (e.code === "Space" && state.inputMode !== "live" && state.results[state.inputMode]) {
        const tag = document.activeElement?.tagName;
        if (tag !== "INPUT" && tag !== "SELECT" && tag !== "BUTTON") {
          e.preventDefault();
          togglePlay();
        }
      }
    });

    $("asrSelect").addEventListener("change", (e) => { state.asr = e.target.value; updateEngineUi(); });
    $("voskPathInput").addEventListener("input", (e) => { state.voskPath = e.target.value; updateEngineUi(); });
    $("dgKeyInput").addEventListener("input", (e) => { state.dgKey = e.target.value; updateEngineUi(); });
    $("thresholdSlider").addEventListener("input", (e) => { state.threshold = Number(e.target.value); updateEngineUi(); });
    $("delaySlider").addEventListener("input", (e) => {
      state.delay = Number(e.target.value);
      updateEngineUi();
      if (state.inputMode === "live") renderLiveTelemetry();
    });

    document.querySelectorAll(".mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextMode = btn.getAttribute("data-mode");
        if (nextMode === state.inputMode) return;
        if (state.isPlaying) {
          getActiveAudio()?.pause();
          state.isPlaying = false;
        }
        state.inputMode = nextMode;
        document.querySelectorAll(".mode-btn").forEach((b) => {
          const on = b === btn;
          b.classList.toggle("is-active", on);
          b.setAttribute("aria-selected", on ? "true" : "false");
        });
        document.querySelectorAll(".mode-pane").forEach((p) => {
          p.classList.toggle("is-active", p.id === `mode-${nextMode}`);
        });
        updateActionBar();
        renderActiveViews();
        if (nextMode === "record") drawRecMeter(0);
      });
    });

    $("pickFileBtn").addEventListener("click", () => $("fileInput").click());
    $("fileInput").addEventListener("change", (e) => {
      if (e.target.files?.[0]) handleRealFile(e.target.files[0]);
    });
    const dz = $("dropzone");
    dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("is-dragover"); });
    dz.addEventListener("dragleave", () => dz.classList.remove("is-dragover"));
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("is-dragover");
      if (e.dataTransfer?.files?.[0]) handleRealFile(e.dataTransfer.files[0]);
    });

    $("recToggleBtn").addEventListener("click", toggleRecording);

    $("primaryActionBtn").addEventListener("click", () => {
      if (state.inputMode === "live") {
        if (state.liveRunning) stopLiveMic();
        else startLiveMic();
      } else {
        runAnalysis();
      }
    });
    $("secondaryActionBtn").addEventListener("click", () => { state.cancelProcessing = true; });

    $("playToggleBtn").addEventListener("click", togglePlay);
    $("abCensBtn").addEventListener("click", () => switchAbTrack("cens"));
    $("abOrigBtn").addEventListener("click", () => switchAbTrack("orig"));
    $("downloadWavBtn").addEventListener("click", () => {
      const res = state.results[state.inputMode];
      if (!res?.censBlob) return;
      const url = URL.createObjectURL(res.censBlob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${res.fileName.replace(/\.[^.]+$/, "") || "bipin"}_censored.wav`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });

    $("injectLiveHitBtn").addEventListener("click", triggerSimulatedLiveHit);

    const canvas = $("waveCanvas");
    const waveBay = $("waveBay");
    const hoverTip = $("hoverTip");
    const timeFromX = (clientX) => {
      const res = state.results[state.inputMode];
      if (!res) return 0;
      const rect = canvas.getBoundingClientRect();
      const padL = 8;
      const padR = 8;
      const usableW = Math.max(1, rect.width - padL - padR);
      return Math.max(0, Math.min(1, (clientX - rect.left - padL) / usableW)) * res.duration;
    };

    let scrubbing = false;
    canvas.addEventListener("pointerdown", (e) => {
      scrubbing = true;
      canvas.setPointerCapture(e.pointerId);
      seekAudioTo(timeFromX(e.clientX), false);
    });
    canvas.addEventListener("pointermove", (e) => {
      const t = timeFromX(e.clientX);
      state.hoverTime = t;
      const rect = canvas.getBoundingClientRect();
      const relX = Math.max(28, Math.min(rect.width - 28, e.clientX - rect.left));
      hoverTip.textContent = `${t.toFixed(2)}s`;
      hoverTip.style.left = `${relX + 10}px`;
      hoverTip.style.opacity = "1";
      if (scrubbing) seekAudioTo(t, false);
      else if (!state.isPlaying) drawResultWaveform();
    });
    canvas.addEventListener("pointerleave", () => {
      state.hoverTime = null;
      hoverTip.style.opacity = "0";
      if (!state.isPlaying) drawResultWaveform();
    });
    canvas.addEventListener("pointerup", () => { scrubbing = false; });

    new ResizeObserver(() => {
      if (state.inputMode === "live") drawLiveWaveform();
      else if (state.results[state.inputMode]) drawResultWaveform();
      if (state.inputMode === "record") drawRecMeter(state.recLevel);
    }).observe(document.body);
    new ResizeObserver(() => {
      if (state.results[state.inputMode]) drawResultWaveform();
    }).observe(waveBay);
  }

  let savedTheme = "light";
  try {
    savedTheme = localStorage.getItem("bipin-theme") || "light";
  } catch (_) {}

  renderCategories();
  refreshWordLists();
  bindEvents();
  applyTheme(savedTheme);
  updateEngineUi();
  renderActiveViews();
})();
