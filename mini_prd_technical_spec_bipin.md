# Mini-PRD & Technical Spec — Bipin (v0.1 Modular Prototype)

**Nama Produk:** Bipin (*Real-Time Live Stream Profanity & Blacklist Filter*)

**Versi:** v0.1 (Modular Prototype)

**Target Konteks:** Tugas Proyek Mata Kuliah *Speech Recognition* & Validasi Purwarupa Produk

---

## 1. Ringkasan Produk & Tujuan
* **Masalah:** *Streamer* dan kreator konten kesulitan mencegah kata-kata kasar (Indonesia, bahasa daerah, slang *gaming* Inggris) atau penyebutan nama merek kompetitor sponsor yang muncul mendadak saat *live streaming*.
* **Solusi:** Aplikasi pemrosesan audio berbasis Python & Streamlit yang menahan aliran audio selama $1.5\text{--}5.0\text{ detik}$ (*ring buffer*), mendeteksi ucapan secara *real-time*, mencocokkannya dengan kamus/blacklist, lalu menyensor segmen kata terlarang dengan nada *beep* ($1000\text{ Hz}$) atau *mute* sebelum diteruskan ke OBS/output.
* **Target Fase Ini:** Prototipe modular dengan opsi pilihan metode di UI (ASR Engine, Audio Source, dan Text Matcher) untuk kebutuhan *benchmarking* akademik (mata kuliah *Speech Recognition*) serta adaptasi terhadap spesifikasi perangkat pengguna.

---

## 2. Kebutuhan Fungsional (Functional Requirements)

| ID | Fitur | Spesifikasi & Opsi yang Harus Tersedia |
| :--- | :--- | :--- |
| **FR-01** | **Modular ASR Engine Selector** | Pengguna dapat memilih 1 dari 3 mesin ASR lewat *dropdown*:<br>1. `Faster-Whisper` (sub-opsi model: `tiny`, `base`, kuantisasi `int8`)<br>2. `Vosk` (model ringan *offline* ID/EN)<br>3. `Cloud API` (adapter untuk Deepgram/AssemblyAI via API Key)<br>*Catatan:* Wajib menggunakan **Lazy Loading** (`@st.cache_resource`) agar model hanya dimuat ke RAM/VRAM saat dipilih. |
| **FR-02** | **Modular Audio Source Selector** | Pengguna dapat memilih 1 dari 3 sumber input audio:<br>1. `VB-Cable / Virtual Input` (menangkap perangkat input audio aktif)<br>2. `WASAPI Loopback` (menangkap audio *speaker* Windows)<br>3. `File Simulator` (mengunggah file `.wav` atau `.mp3` untuk simulasi *streaming* & demo kelas). |
| **FR-03** | **Modular Text Matching Selector** | Pengguna dapat memilih 1 dari 3 algoritma pencocokan kata:<br>1. `Exact Match` (pencocokan kata persis)<br>2. `Fuzzy Match` (`rapidfuzz` dengan *slider* ambang kemiripan $70\%\text{--}100\%$)<br>3. `Phonetic Match` (pencocokan berbasis kode bunyi fonetik + variasi ejaan). |
| **FR-04** | **Ring Buffer & Audio Masking** | *Buffer* audio yang dapat diatur antara **$1.5$ hingga $5.0\text{ detik}$** (default $3.0\text{s}$). Jika kata terlarang terdeteksi pada rentang waktu $t_{\text{start}}$ hingga $t_{\text{end}}$ (ditambah *padding* $\pm 0.1\text{s}$), aplikasi menimpa amplitudo segmen tersebut dengan gelombang sinus $1000\text{ Hz}$ (**Beep**) atau $0$ (**Mute**). |
| **FR-05** | **Voice Activity Detection (VAD)** | Integrasi **Silero VAD** sebagai *gatekeeper* sebelum ASR agar model tidak memproses bagian hening atau efek suara game non-vokal. |
| **FR-06** | **Kamus & Custom Blacklist** | File `kamus.json` dengan *toggle* ON/OFF per kategori (`id_umum`, `id_daerah`, `en_gaming`, `hate_speech`) serta kotak input *Custom Blacklist* (mis. nama merek kompetitor) yang langsung aktif di memori dan tersimpan. |
| **FR-07** | **Monitoring & Metrik Evaluasi** | Dashboard Streamlit menampilkan status *live*, log kata yang tersensor beserta *timestamp* dan skor kemiripan, metrik latensi pemrosesan (*processing time per chunk*), serta perbandingan visual *waveform* sebelum vs. sesudah sensor. |

---

## 3. Prinsip Desain UI/UX (Apple-Inspired Utility Aesthetic — Anti-AI Slop)
Antarmuka Streamlit harus dirancang menyerupai utilitas audio profesional modern ala **Apple / macOS Sonoma / Logic Pro** yang bersih, fungsional, dan presisi:

* **Anti-AI Slop Rules:** Dilarang menggunakan gradasi warna neon ungu/biru-cyan mencolok, *glowing shadow* berlebihan, *emoji* dekoratif di setiap judul, atau tata letak kartu bertumpuk yang berantakan.
* **Sistem Warna & Permukaan:**
  * Gunakan mode gelap netral (*Space Black / Carbon*) dengan latar utama `#0A0A0C`, permukaan panel sekunder `#141417`, serta garis pemisah halus (*hairline border* `1px solid rgba(255, 255, 255, 0.08)`).
  * Gunakan satu warna aksen fungsional ala Apple System Blue (`#0A84FF`) untuk kontrol aktif, hijau sistem (`#30D158`) untuk status aman/aktif, kuning amber (`#FFD60A`) untuk deteksi suara (VAD), dan merah sistem (`#FF453A`) eksklusif untuk penanda segmen yang disensor.
* **Tipografi & Hierarki Visual:**
  * Gunakan sistem font *sans-serif* bersih (`Inter`, `-apple-system`, `SF Pro Display`) dengan *tabular numbers* (`font-variant-numeric: tabular-nums`) pada seluruh angka latensi, *timestamp*, dan metrik agar angka tidak bergeser saat diperbarui *real-time*.
  * Berikan *whitespace* yang lega antar-elemen dan gunakan *segmented controls* atau *minimalist pills* daripada tombol kotak besar yang kaku.

---

## 4. Kontrak Antarmuka Antar-Modul (System Architecture)
Agar setiap opsi mudah diganti atau dihapus di masa depan tanpa merusak alur utama, semua modul wajib mematuhi format data standar:

* **Audio Chunk Standard:** `np.ndarray` (`dtype=np.float32`, *mono*, `sample_rate=16000`).
* **ASR Output Standard:** `list[dict]` dengan format:
  ```python
  [{"word": str, "start": float, "end": float, "confidence": float}]
  ```
* **Matcher Output Standard:** `list[dict]` berisi daftar segmen yang harus disensor:
  ```python
  [{"word": str, "matched_term": str, "score": float, "start": float, "end": float}]
  ```

---

## 5. Kriteria Penerimaan (Acceptance Criteria)
1. Aplikasi berjalan stabil tanpa *crash* saat pengguna berpindah-pindah opsi ASR, Audio Source, atau Matcher di *sidebar* Streamlit.
2. Mode **File Simulator** dapat memutar file audio uji coba, menyensor kata terlarang secara *real-time* sesuai *buffer delay*, dan memungkinkan pengguna mengunduh hasil audio yang sudah tersensor (`.wav`).
3. Seluruh komponen eksternal (seperti API Key atau model *offline* yang belum diunduh) ditangani dengan pesan status yang jelas di UI (*graceful fallback*), bukan *traceback error*.
4. Tampilan UI bersih, terstruktur, dan mematuhi prinsip desain utilitas ala Apple tanpa elemen dekoratif generik.