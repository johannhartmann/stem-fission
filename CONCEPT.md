# Architektur- und Umsetzungskonzept: `stem-fission` Single-Stem VST3/CLAP/AU-Plugin (v3, MIT)

> **Ziel:** Produktionsreifes, vollständig lokal laufendes **MIT-lizenziertes 1-Spur-Plugin** (`CLAP` + `VST3` + `AUv2` auf macOS ARM64; `CLAP` + `VST3` auf Windows x86_64 und Windows ARM64) auf Basis von `stem-fission` — **ohne Python-Laufzeit**, **ohne 4-Stem-Ausgang**, **mit getrennten Shared-Encoder-/Stem-Packs auf Hugging Face Hub** und **mit strikter Echtzeit- und Prozess-/Thread-Sicherheit**.

---

## 1. Produktumfang, Lizenz & Zwei-Repo-Architektur

### 1.0 Zwei-Repo-Trennung (durchgehend MIT)
| Repository | Inhalt & Verantwortung | Lizenz |
|---|---|---|
| **`johannhartmann/stem-fission`** *(dieses Repo, Python/ML)* | Optimierte Referenz-Inferenz (`perf/triton-fp8`), Experimente (`exp/distill-pyramid`), **Model-Export-, Quantisierungs-, Kalibrierungs- und Verifikations-Toolchain** (ONNX inkl. External Data, CoreML `.mlpackage`, optional GGUF), `manifest.json`-v1- & SHA-256-Generator, C++-DSP-Goldvektoren und Hugging-Face-Hub-Publishing | **MIT** *(Gewichte behalten `LICENSE` + `LICENSE_PupuM2D`)* |
| **`johannhartmann/stem-fission-vst`** *(neues Repo, C++20)* | Shared C++20 DSP Core, `IModelBackend` (`CoreML`, `ONNX Runtime`, optional `ggml`), Plugin-Shell (**`CLAP` + `free-audio/clap-wrapper` → `VST3` / `AUv2` / optional `ARA2`** bzw. direktes **Steinberg VST3 SDK ≥ 3.8.0**), leichtgewichtiges UI (`Dear ImGui` / natives View), HF-Model-Pack-Downloader, GoogleTest/`pluginval`/`auval`, CI-Matrix (`win-x64`, `win-arm64`, `osx-arm64`), Signierung & GitHub Releases | **MIT** *(Hinweis: „VST“ bleibt Marke von Steinberg; Trademark-Richtlinien beachten)* |

**Warum kein JUCE 8:** JUCE 8 ist GPLv3/Commercial und kollidiert mit einer reinen **MIT-Lizenz** sowie mit proprietären EP-DLLs (`NvTensorRtRtx`, `QNN`). Seit **Oktober 2025** steht das **Steinberg VST3 SDK (v3.8.0+)** unter **MIT**, und **`CLAP` + `clap-wrapper`** sind ebenfalls **MIT** — damit ist der gesamte Plugin-Stack sauber permissiv lizenziert.

**Vertrag zwischen beiden Repos:**
1. Versioniertes **Model-Pack-Schema (`manifest.json` v1)** inkl. `schema_version`, SHA-256, `input_dtypes`/`output_dtypes`, `tensor_layout` und HF-Revision-Pinning. Unbekannte Major-`schema_version` → klares UI-Update-Flag, kein Absturz.
2. Versionierte **DSP-Goldvektoren** (`44.1 / 48 / 96 kHz` Resampling, Mel, STFT, iSTFT, OLA) als Release-Asset von `stem-fission` (nicht per Git-LFS ins Plugin-Repo einchecken).

### 1.1 Unterstützte Zielplattformen & Silizium-Pfade
| Plattform | Architektur | Formate | Primäres ML-Backend | Hardware-Target | Min. OS |
|---|---|---|---|---|---|
| Windows Desktop | `x86_64` | CLAP, VST3 | **1 Runtime: Windows ML 2.x / ONNX Runtime** (`ExecutionProviderCatalog`) | **NVIDIA:** `NvTensorRTRtx` → **Intel:** `OpenVINO` → **AMD:** `AMDGPU` (Radeon GPU, DxCGC) / `VitisAI` (NPU) → **Fallback:** `WebGpu` / `DirectML` → CPU (`AVX2`/`AVX-512`) | Win 11 24H2 *(Win 10: ORT + DirectML)* |
| Windows ARM | `arm64` | CLAP, VST3 | **1 Runtime: Windows ML 2.x / ONNX Runtime** (`ExecutionProviderCatalog`) | Qualcomm Hexagon HTP (**`QNN`**, `O=3`) → Adreno GPU (**`DirectML`** / `WebGpu`) → CPU (`NEON`/`KleidiAI`) | Win 11 24H2 |
| macOS Apple Silicon | `arm64` | CLAP, VST3, AUv2 | **CoreML (`.mlmodelc`)** | Apple Neural Engine (**ANE**) + Apple GPU (Unified Memory) | macOS 13+ |

### 1.2 Modellumfang & Shared-Encoder-Packs (nur 1 Zielspur)
Alle Gewichte liegen als **separate, versionierte Repos/Packs auf Hugging Face Hub** — niemals im Plugin-Bundle. **`v1-Large` trennt Shared-Encoder-Pack und Stem-Separator-Packs**, damit beim Hinzufügen eines zweiten/dritten Stems der `~1,7 GB` große Encoder nicht erneut geladen wird:

| Pack | Params | Gewichte (`FP16`) | Gewichte (`INT8`/`W8A16`) | Peak-RAM (Inferenz)* | Disk-Cache (Engine/Context)* | Anmerkung |
|---|---:|---:|---:|---:|---:|---|
| `v1-large-encoder` *(shared)* | 839,6 M (`d=1280`, 32 Blöcke) | ~1,68 GB | ~0,84 GB | ~2,6–3,2 GB | ~0,8–1,8 GB | Einmalig für `vocals`/`drums`/`bass` |
| `v1-large-sep-{vocals,drums,bass}` | 64,8 M (`d=512`, 8 axial, `ref=3`) | ~0,13 GB / Stem | ~0,07 GB / Stem | ~3,0–4,2 GB (mit Enc) | ~0,1–0,3 GB | `passes=1` verliert nur **−0,47 dB** auf `vocals` (15,61 vs. 16,08 dB `bf16` 3-pass) |
| `dereverb-v1-large-{encoder,sep}` | 839,6 M + 69,0 M (`loudest_channel=True`) | ~1,82 GB ges. | ~0,91 GB ges. | ~3,0–4,2 GB | ~1,0–2,0 GB | 1-Pass; optional `reverb = mix - vocals` |
| `v1-small` *(1 gewählter Stem)* | 403,1 M + 40,4 M (`strides=(1,2,4,8,8,4,2,1)`) | ~0,89 GB ges. | ~0,44 GB ges. | ~1,6–2,4 GB | ~0,5–1,0 GB | **Halbe Größe, ~3× schneller**, Reihenfolge **`("drums", "bass", "other", "vocals")`** |

*\* Ziel-Obergrenzen inkl. Runtime-Workspace und Aktivierungen — final in Phase 3 auf 8-GB-/16-GB-Referenzgeräten zu verifizieren. Auf **8-GB-Apple-Silicon-Geräten** ist `v1-Small` der einzig empfohlene Live-Kandidat.*

*Hinweis zu `other`:* `v1-Large` berechnet `other` als `mix - vocals - drums - bass` (3 Separator-Läufe). Für das 1-Spur-Plugin wird `other` ausschließlich über `v1-Small` (Kanal-Index **`2`**) angeboten.

### 1.3 Korrektes Latenz-, Tail- & Betriebsmodell
`stem-fission` wurde fest auf **8-Sekunden-Fenstern** (`352.800` Samples @ `44.1 kHz`) trainiert; kürzere Fenster brechen die Kontextannahme, längere (`>= 12 s`) verschlechtern cSDR deutlich (vgl. [OPTIMIZATIONS.md](OPTIMIZATIONS.md)).

1. **Live-Stream-Modus (Insert-Effekt mit fester PDC & Tail):**
   * Fester **8-s-Chunk** (`CHUNK_LEN = 352.800`), **`fade = 2,0 s`**, **`hop = 6,0 s`**, kein Edge-Reflection-Padding im kontinuierlichen Stream.
   * **PDC-Formel:** `PDC = CHUNK_LEN + infer_budget`.
     * **`Standard-Live-Profil` (`infer_budget = 6,0 s`):** **`PDC = 14,0 s`** (`617.400` Samples @ 44.1 kHz, `672.000` @ 48 kHz, `1.344.000` @ 96 kHz).
     * **`Fast-Live-Profil` (`infer_budget = 2,0 s`, nur schnelle Desktop-GPUs):** **`PDC = 10,0 s`**.
   * **`getTailLengthSeconds()` liefert exakt `PDC_seconds`**, damit DAW-Bounces die letzten bis zu `14 s` Audio vollständig auslesen und nicht abschneiden.
   * **Keine dynamische PDC-Änderung während Playback:** Ein Wechsel von `passes=1` auf `passes=3` ändert die PDC **nicht** live (viele DAWs stottern/crashen sonst); das UI warnt nur, falls die geschätzte Laufzeit das `infer_budget` überschreitet.
   * **Überlauf-Schutz:** Reißt ein Chunk sein `infer_budget`, blendet der Audio-Thread knacksfrei auf die **phasengleich verzögerte Dry-DelayLine** (Bypass).
   * **Transport-Reset / Seek / Loop:** Synchrones Zurücksetzen von Ringbuffer, OLA-Akkumulator und `infer_budget`-Counter bei Diskontinuität/Play-Start.
2. **DAW-Offline-Bounce (`isNonRealtime() == true`):**
   * Der Worker läuft **synchron blockierend** pro Chunk (kein Timeout, kein Dry-Bypass), deterministisches Rendering.
3. **Offline-/Clip-Render-Modus (ARA2 via `clap-wrapper` / In-Plugin Clip-Export):**
   * Kein Echtzeit-Deadline-Druck; nutzt optional symmetrisches Reflection-Edge-Padding und einen getrimmten letzten kurzen Chunk. Primärer Workflow für schwächere Hardware und `v1-Large` 3-pass.

---

## 2. Gesamtarchitektur

### 2.1 Komponentenübersicht

```mermaid
flowchart TD
    DAW["DAW Host (process / isNonRealtime / ARA2)"] --> RT["Real-Time Audio Shell (CLAP / VST3, Lock-Free)"]
    RT -->|"Dry DelayLine (exakt PDC-verzögert)"| MIX["Dry/Wet Mixer & Bypass Crossfade"]
    RT -->|"SPSC RingBuffer (Input PCM)"| W["Inference Worker Thread"]
    W -->|"Resample, Downmix, Log-Mel, STFT"| DSP["Shared C++20 DSP Core (vDSP / PFFFT)"]
    DSP -->|"mel + spec_in"| IF["IModelBackend (Atomares separateChunk / ScopedLock)"]
    IF --> CM["macOS arm64: CoreML (.mlmodelc, ANE + GPU)"]
    IF --> ORTX["Windows x64: ORT C API (TRT-RTX / OpenVINO / DirectML / CPU)"]
    IF --> ORTA["Windows arm64: ORT C API (QNN HTP / DirectML / CPU)"]
    IF -.->|"Kontingenz bei Graph-Splits"| GGML["ggml Backend (Metal / Vulkan)"]
    IF -->|"masks (selected stem / iterative loop)"| DSP
    DSP -->|"Complex Mask, Consistency, iSTFT, OLA"| W
    W -->|"SPSC RingBuffer (Stem PCM)"| MIX
    MIX --> DAW
```

### 2.2 Lifecycle-, DLL-Isolations- & Thread-Sicherheit
* **Keine Arbeit im Host-Scan:** Niemals Modell-Loading, EP-Init oder Netzwerk-I/O im Constructor / Factory-Scan (Host-Timeout oft `100 ms`). Erst asynchron nach expliziter Aktivierung / `prepare`.
* **Keine rohen `static` Singletons:** Explizit referenzgezählter Session-Manager gebunden an Init/Teardown der Instanzen (verhindert Destructor-Order-Crashes beim Plugin-Unload in Logic/Cubase).
* **Windows-Laufzeit & DLL-Isolationsschutz:**
  * **1 einzige Windows-Inferenz-API:** **Windows ML 2.x (`Microsoft.Windows.AI.MachineLearning`)** übernimmt auf Windows 11 24H2+ die automatische Bereitstellung und Registrierung aller Vendor-EPs (`NvTensorRTRtx`, `OpenVINO`, `AMDGPU`, `VitisAI`, `QNN`, `WebGpu`) über `ExecutionProviderCatalog` — **kein** manuelles Bundling von 4 Vendor-SDKs.
  * **Kein `DllMain`-Bootstrap:** Windows-ML-/WinRT-Initialisierung läuft **ausschließlich im Worker-Thread** (oder optional in einem kleinen Helper-Prozess, der zugleich `onnxruntime.dll`-Versionskonflikte zwischen zwei ML-Plugins im selben DAW-Host vollständig eliminiert).
  * **Windows-10-Fallback:** Selbstenthaltendes `onnxruntime.dll` (MIT) + `DirectML`, explizit geladen via `LoadLibraryExW(..., LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)`.
  * *In Phase 3 verpflichtend testen:* Laden zweier unterschiedlicher `onnxruntime.dll`-Versionen im selben Test-Host.
* **Instanz-Sharing & Fairness (kein Audio-Leaking!):**
  * Eine geteilte Backend-Session pro Model-Pack wird **nur** über **atomare `separateChunk()`-Aufrufe** (mit explizitem `ScopedSessionLock`) genutzt — niemals durch ungeschützte Zwei-Phasen-Aufrufe zwischen konkurrierenden Instanzen!
  * Ab `> 1` aktiver Live-Instanz warnt das UI vor Durchsatz-Teilung (`t_eff ≈ N_active × t_chunk`) und empfiehlt Offline-Render/Freeze.
* **Strikte Thread-Trennung:**
  * **Audio-Thread:** Keine Allokationen, Locks, Syscalls, Exceptions, ML-Calls. Dry-`DelayLine` (`10,75 MB` bei `96 kHz` Stereo `float32` @ `14 s` PDC) wird fest bei `prepare()` vorallokiert.

---

## 3. Shared C++20 DSP Core

| Schritt | Exakte Spezifikation (aus `encoder.py`, `separator.py`, `pipeline.py`) |
|---|---|
| Mono-/Stereo-Eingang | `1-in/1-out`, `1-in/2-out` und `2-in/2-out`. Mono-Input wird als `(x, x)` verarbeitet; bei `1-out` wird `mean(L, R)` ausgegeben. |
| Host ↔ Core Resampling | Bei `host_sr != 44100` (`48 kHz`, `96 kHz`): `sinc_interp_kaiser` (`lowpass_filter_width=64`, `rolloff=0.95`, `beta=14.77`, `float32`). |
| Chunking & Edge-Handling | `CHUNK_LEN = 352800`, `fade = 88200`, `hop = 264600`. Lineare Fade-Rampen wie `StemSeparator._window()`. Letzter kurzer Clip-Chunk (Offline): `reflect` bei `len > CHUNK_LEN / 2`, sonst zero-pad auf `352800`, danach trimmen. |
| Encoder-Downmix | `v1-Large`/`v1-Small`: `mean(L, R)`. `dereverb-v1-Large`: lauterer Kanal (`argmax(sum(x^2))`, `loudest_channel=True`). |
| Encoder-Resample | `44100 Hz → 24000 Hz` (`192000` Samples), **`sinc_interp_hann`** (`lowpass_filter_width=6`, `rolloff=0.99` — `torchaudio`-Defaults aus `encoder.py`, **nicht** `sinc_interp_kaiser`!). |
| Log-Mel-Spektrogramm | Reflect-Pad `392` links/rechts → `192784`. `N_FFT=1024`, `HOP=240`, `center=False`, Hann-Window → `800` Frames. `mag = sqrt(re^2 + im^2 + 1e-9)`. Slaney-Filterbank (`128`, `0..12000 Hz`, norm=`slaney`). Norm: `(log(max(mel, 1e-5)) - (-4.089994845986366)) / 2.0242277159094813`. |
| Separator-STFT | `N_FFT=2048`, `HOP=441`, `center=True` (Reflect-Pad `1024` links/rechts), Hann-Window → **`801` Frames × `1025` Bins**. Re/Im als separate reelle Kanäle. |
| Komplexe Maskierung | `v1-Large` (`is_iterative=true`): Start `estimates = mix / 2` für `(target, rest)`. Pro Pass: komplexe Multiplikation über `inputs=2`, `iSTFT(length=352800)`, Mixture-Consistency `est += (mix - sum(est)) / 2`. `v1-Small`/`dereverb`: `inputs=1`, nur der gewählte **`stem_channel_index`** wird `iSTFT`-rekonstruiert (**−75 % iSTFT bei `v1-Small`**). Optional `dereverb`: `reverb = mix - vocals`. |
| Dry/Wet Phase-Alignment | Fest allokierte **Dry-`DelayLine`** über exakt `PDC`-Samples → `dry_delayed * (1 - wet) + wet_stem * wet` ohne Kammfilter. |
| FFT-Backends | macOS ARM64: **`Accelerate` (`vDSP_fft_zrip`)**; Windows x64/ARM64: **`pocketfft`** oder **`PFFFT`** (BSD, AVX2 + NEON). |

---

## 4. `IModelBackend` (Atomar & Device-Resident — kein Cross-Instance-Leak)

Um sowohl den `~560 MB` großen Copy-Overhead pro 3-Pass-Chunk als auch **Audio-Leaking** zwischen konkurrierenden Instanzen auszuschließen, ist die komplette Chunk-Ausführung **atomar** (Encoder + interne Features + Pass-Loop innerhalb eines Scoped-Locks bzw. eigenen Session-Kontexts):

```cpp
struct BackendCaps {
    std::string name;          // z. B. "CoreML-ANE", "ORT-NvTensorRtRtx", "ORT-QNN-HTP"
    std::string precision;     // "fp16", "fp8", "w8a16", "int8"
    size_t estimatedPeakRamMB;
};

struct ChunkRequest {
    const float* mel;          // [1, 1, 800, 128]
    const float* specIn;       // [1, C_in, 801, 1025] (für pass 0; iterative Loops rufen Callback oder iSTFT)
    int passIdx;               // 0..passes-1
    bool reuseCachedFeatures;  // true nur innerhalb derselben gelockten Transaktion!
    float* masksOut;           // [1, C_out, 801, 1025]
};

class IModelBackend {
public:
    virtual ~IModelBackend() = default;
    virtual BackendCaps capabilities() const = 0;
    virtual bool load(const ModelPackManifest& encManifest,
                      const std::filesystem::path& encDir,
                      const ModelPackManifest& sepManifest,
                      const std::filesystem::path& sepDir) = 0;
    virtual void unload() = 0;

    // Hält Session-Mutex für alle Passes eines Chunks (kein Feature-Leaking zwischen Instanzen!).
    // Für non-iterative (v1-Small / dereverb) genügt 1 Aufruf von runPass mit reuseCachedFeatures=false.
    virtual std::unique_ptr<ISessionTransaction> beginChunk(const float* mel) = 0;
};

class ISessionTransaction {
public:
    virtual ~ISessionTransaction() = default;
    // Verwendet die in beginChunk() device-resident erzeugten Features.
    virtual bool runSeparatorPass(const float* specIn, int passIdx, float* masksOut) = 0;
};
```

*(Die `ISessionTransaction` hält den Session-Mutex genau für die Dauer der `1..3` Passes eines einzelnen Chunks — **keine** Möglichkeit, dass Instanz B die gecachten Encoder-Features von Instanz A überschreibt!)*

### 4.1 Exakte statische Tensor-Shapes (8-s-Chunk)
| Modell | Subgraph | Input-Shapes | Output-Shapes |
|---|---|---|---|
| `v1-Large` (1 Stem) | `encoder` *(inkl. Interp + LN)* | `mel: [1, 1, 800, 128]` | `features: [1, 800, 33, 1024]` *(device-resident)* |
| `v1-Large` (1 Stem) | `separator_pass` | `spec_in: [1, 8, 801, 1025]`, `features: [1, 800, 33, 1024]`, `pass_emb: [1, 512]` | `masks: [1, 16, 801, 1025]` |
| `dereverb-v1-Large` | `encoder` *(inkl. Interp + LN)* | `mel: [1, 1, 800, 128]` | `features: [1, 800, 33, 1024]` *(device-resident)* |
| `dereverb-v1-Large` | `separator` | `spec_in: [1, 4, 801, 1025]`, `features: [1, 800, 33, 1024]` | `masks: [1, 4, 801, 1025]` |
| `v1-Small` | `encoder` *(inkl. Interp + LN)* | `mel: [1, 1, 800, 128]` | `features: [1, 800, 25, 1024]` *(device-resident)* |
| `v1-Small` | `separator` | `spec_in: [1, 4, 801, 1025]`, `features: [1, 800, 25, 1024]` | `masks: [1, 16, 801, 1025]` |

**Export-Anpassungen am PyTorch-Modell:**
1. **`_interpolate` + `LayerNorm(1024)` im `encoder`-Export:** Lineare Interpolation entlang der Zeitachse (`200 → 800`, als **`[1, 33, 1024, 200] @ [200, 800]`** bzw. verifiziertes `Resize(linear)` — **niemals** als `[800, 200] @ [200, 33792]`!). Bei `v1-Small` ggf. direkt pro Adapter-Stride testen.
2. **`pass_embedding` als `[1, 512]`-Input** (vorgeladen aus `pass_embeddings.bin`) — keine `Gather`-Ops.
3. **2D-/1D-`RoPE`-Tabellen (`cos, sin`)** aus [rotary.py](stem_fission/rotary.py) als reellwertige Konstanten eingefroren.
4. **4D-`attn_mask`** (`[1, H, Q, K]`) + **Adapter-Zero-Pad** (`800 → 801`) im `separator`-Graph.
5. **ONNX `> 2 GB`-Regel:** `v1-Large` Encoder (`FP32` = `3,36 GB`) und große `FP16`-Modelle zwingend im **External-Data-Format** (`encoder.onnx` + `encoder.onnx.data`).

---

## 5. Plattform-Backends im Detail

### 5.1 macOS ARM64 (Apple Silicon M1–M4): **CoreML (`.mlmodelc`)**
* **Export-Split:** Linux-CI exportiert ONNX & DSP-Goldvektoren; **nur macOS-CI** konvertiert/kompiliert `.mlpackage` → `.mlmodelc` (`xcrun coremlcompiler compile`, macOS-exklusiv).
* **Optimierungen & Formate:**
  * **M1–M4 Baseline:** `coreml-fp16` (`MLProgram`, **`FP32`-`RMSNorm`/`LayerNorm`**).
  * **M1–M3 Speed-Pfad (Tier 1):** `coreml-w8a16` via **`coremltools.optimize.coreml.palettize_weights`** (`per_grouped_channel`, `group_size=16`, 8-Bit-/optional 4-Bit-LUT) — reduziert Speicherbandbreiten-Druck auf dem 840M-Encoder; optional **ANE-friendly `BC1S` (`1×1 Conv2d`)** statt `Linear` testen.
  * **M4+ Speed-Pfad (Tier 2):** `coreml-a8w8` via **`coremltools.optimize.coreml.experimental.linear_quantize_activations`** (nutzt native `int8×int8`-ANE-Pfade auf M4+, `block 0` & `SpectralDecoder` bleiben `FP16`).
* **Compute-Units:** `MLComputeUnitsAll` (ANE + GPU + CPU), statische 8-s-Shapes.
* **Integration:** Objective-C++-Bridge (`CoreMLBackend.mm`); vorgelagerte `MLMultiArray`-Puffer, Encoder-Output direkt als Input-Feature an `separator` (Unified Memory, zero copy).
* **Hardware-Gate (Phase 3):** Im Xcode-CoreML-Report prüfen, dass `RMSNorm`, `SDPA` und `SpectralAttention` (`attn_mask`) `<= 5` Compute-Plan-Splits haben. *Kontingenz:* statisch gelinktes **`ggml-metal`** hinter `IModelBackend`.

### 5.2 Windows x86_64: **1 Runtime (Windows ML 2.x / ONNX Runtime C API)**
* **Einziger Standard-Export (`onnx-fp16`):** Läuft über **`ExecutionProviderCatalog`** ohne Code-Verzweigung auf allen Windows-x64-GPUs (**NVIDIA `NvTensorRTRtx`**, **Intel `OpenVINO`**, **AMD `AMDGPU`**, Fallback `WebGpu`/`DirectML`/CPU).
* **Optionale Tuning-Packs (nur bei passender Hardware automatisch gezogen — identische C++-Runtime!):**
  * **NVIDIA RTX 40 (Ada):** `onnx-modelopt-fp8` (`nvidia-modelopt` QDQ, `block 0` & `SpectralDecoder` **`FP16`**; ~2× Tensor-Core-Durchsatz).
  * **NVIDIA RTX 50 (Blackwell, Tier 2):** `onnx-modelopt-nvfp4-hybrid` (`FP8`-Attn + `NVFP4`-FFN, vgl. unsere Blackwell-Messung: FFN **1,46× schneller als `FP8`**!).
  * **Intel NPU / Arc (Tier 2):** `onnx-nncf-int8` (`NNCF`).
  * **AMD Ryzen AI XDNA NPU (Tier 2):** `onnx-quark-int8` (`VitisAI` EP, **AMD Quark**).
* **Persistenter Cache & Stabilität:** Engine-/JIT-Caches unter `%LOCALAPPDATA%\<vendor>\stem-fission\`, refcounted Session-Manager, alle `Ort::Exception`s innerhalb von `IModelBackend` abgefangen, kein `DllMain`-Init.

### 5.3 Windows ARM64 (Snapdragon X Elite / Plus): **Windows ML 2.x / `QNN` EP**
* **Einheitliche Runtime wie Win x64** — `ExecutionProviderCatalog` liefert automatisch **`QNNExecutionProvider`** (Hexagon HTP NPU v73/v75+):
  * **Tier 1:** **`onnx-qnn-w8a16`** (`AIMET` `QuantSim` + **`htp_graph_finalization_optimization_mode=3` (`O=3`)** + persistentes **`QNN Context Binary` / `EPContext`** für `< 1 s` Folge-Start; `block 0` & `SpectralDecoder` **`FP16`**).
  * **Tier 2:** `onnx-qnn-w4a16` (nur nach cSDR-Gate!).
  * **Fallback:** `onnx-fp16` auf Adreno GPU (`DirectML`/`WebGpu`) oder CPU (`NEON`/`KleidiAI`).

---

## 6. Quantisierungs- & Numerik-Policy (empirisch begründet)

| Komponente / Op | Erlaubte Präzision | Gesperrt | Begründung |
|---|---|---|---|
| **`RMSNorm` & `LayerNorm` Reduktion (`eps=1e-24`!)** | **`FP32` für `mean`, `sum(x^2)`, `var`, `rsqrt`** (bzw. validiertes `eps >= 1e-12` in `FP32`) | Reines `FP16` | In `FP16` **underflowt** `1e-24 → 0.0` (Division durch `0` bei Stille!) **und** **`sum(x^2)` overflowt** `> 65504 → Inf` (z. B. `max|x| ≈ 33` in `v1-Large` Block 30!). |
| `AudioEncoder` **Block 0** | **`FP16`** (bzw. `BF16`) | `FP8`, `INT8`, `INT4` | Outlier drücken kumulative Feature-SNR von `21,4–24,0 dB` auf **`13,2 dB`**. |
| `AudioEncoder` Blöcke `1..N-1` | `FP16`, `FP8` *(nur TRT-RTX/ModelOpt)*, kalibriertes `W8A16`/`INT8` | Unkalibriertes `INT4` / per-tensor `FP8` | `FP8`: **`21,4 dB` (`v1-Large`) / `24,0 dB` (`v1-Small`)** bei **−0,02 bis −0,07 dB** cSDR-Delta. |
| `Separator` axiale Blöcke | `FP16`, `FP8` *(nur TRT-RTX/ModelOpt)*, kalibriertes `W8A16`/`INT8` | Per-tensor `FP8`, `all_axial NVFP4` | Per-row/block `FP8`: **−0,03 dB** cSDR; `all_axial NVFP4`: `drums` fiel auf `13,7 dB` SNR. |
| `SpectralEncoder` | `FP16` (primär) | Unkalibriertes `INT8`/`INT4` | Geringer Laufzeitanteil nach `channels_last`-Convs. |
| **`SpectralDecoder`** | **`FP16`** (zwingend) | `FP8`, `INT8`, `INT4` | Direkt vor komplexer STFT-Maske; FP8-SwiGLU kostete **13–20 dB SNR**. |

### 6.1 Export-Matrix (Tier 1 = v1.0, Tier 2 = v1.1)
Die Export-Toolchain in `stem-fission` erzeugt **genau die für jede Silizium-Klasse schnellsten nativen Formate** (keinen generischen kleinsten gemeinsamen Nenner):

| `backend_format` | Toolchain | Ziel-Hardware | Tier |
|---|---|---|---|
| `onnx-fp16` *(External Data, Default)* | `torch.onnx.export` + `FP16`-Konvertierung (`FP32` Norms) | **Alle** Windows-GPUs (`NvTensorRTRtx`, `OpenVINO`, `AMDGPU`, `WebGpu`/`DirectML`, Adreno) | **Tier 1 (v1.0)** |
| `onnx-modelopt-fp8` *(opt. Tuning)* | **`nvidia-modelopt`** (PTQ QDQ, `block 0`/`SpectralDec` `FP16`) | NVIDIA **RTX 40 / 50** (`NvTensorRTRtx` EP) | **Tier 1 (v1.0)** |
| `onnx-qnn-w8a16` | **`AIMET`** (`QuantSim`) + **`QNN O=3`** + **`EPContext`** | **Snapdragon X** (`QNN` HTP NPU) | **Tier 1 (v1.0)** |
| `coreml-fp16` / `coreml-w8a16` | **`coremltools`** + **`palettize_weights`** (`per_grouped_channel`, `group_size=16`) | **Apple Silicon M1–M4** (ANE + GPU) | **Tier 1 (v1.0)** |
| `onnx-modelopt-nvfp4-hybrid` | **`nvidia-modelopt`** (`FP8`-Attn + **`NVFP4`-FFN**) | NVIDIA **RTX 50 Blackwell** (`NvTensorRtRtx`) | Tier 2 (v1.1) |
| `onnx-nncf-int8` | **`NNCF`** (stat. `INT8` PTQ / SmoothQuant / `INT4_SYM` weight-only) | **Intel Core Ultra / Arc / AI Boost NPU** (`OpenVINO` EP) | Tier 2 (v1.1) |
| `onnx-quark-int8` | **`AMD Quark`** (QDQ-ONNX) | **AMD Ryzen AI XDNA NPU** (`VitisAI` EP) | Tier 2 (v1.1) |
| `onnx-qnn-w4a16` | **`AIMET`** (`W4A16`) + `QNN O=3` + `EPContext` | **Snapdragon X** (nur nach cSDR-Gate!) | Tier 2 (v1.1) |
| `coreml-a8w8` | **`coremltools.optimize`** (`linear_quantize_activations`) | **Apple M4+** (native `int8×int8` ANE) | Tier 2 (v1.1) |

*Kalibrierungsset für alle Quantisierungen (`ModelOpt`, `AIMET`, `NNCF`, `Quark`, `coremltools`):* 200 deterministische, aktive 8-s-Ausschnitte aus **`MUSDB18-HQ/train`** (niemals `test`).

---

## 7. Model-Pack-Schema (`manifest.json` v1) & Distribution

### 7.1 Vollständige Beispiele (Shared-Encoder & Separator-Pack)

**`v1-large-encoder` (`pack_role: "encoder"`):**
```json
{
  "schema_version": 1,
  "pack_id": "v1-large-encoder-onnx-fp16-v1.0.0",
  "pack_role": "encoder",
  "requires_encoder_pack_id": null,
  "model_variant": "v1-Large",
  "backend_format": "onnx-fp16",
  "precision": "fp16",
  "tensor_layout": "NCHW",
  "input_dtypes": { "mel": "float16" },
  "output_dtypes": { "features": "float16" },
  "min_os": { "windows": "10.0.19045", "macos": "13.0" },
  "min_runtime": { "onnxruntime": "1.22.0", "ep": "directml" },
  "audio": {
    "sample_rate": 44100, "encoder_sample_rate": 24000,
    "chunk_len_samples": 352800, "hop_samples": 264600, "fade_samples": 88200,
    "loudest_channel": false,
    "enc_n_fft": 1024, "enc_hop": 240, "n_mels": 128,
    "mel_mean": -4.089994845986366, "mel_std": 2.0242277159094813,
    "window": "hann"
  },
  "model": { "output_layers": 33, "feature_dim": 1024 },
  "files": [
    { "path": "encoder.onnx", "bytes": 240000, "sha256": "..." },
    { "path": "encoder.onnx.data", "bytes": 1680000000, "sha256": "..." }
  ]
}
```

**`v1-large-sep-vocals` (`pack_role: "separator"`):**
```json
{
  "schema_version": 1,
  "pack_id": "v1-large-sep-vocals-onnx-fp16-v1.0.0",
  "pack_role": "separator",
  "requires_encoder_pack_id": "v1-large-encoder-onnx-fp16-v1.0.0",
  "model_variant": "v1-Large",
  "backend_format": "onnx-fp16",
  "precision": "fp16",
  "tensor_layout": "NCHW",
  "input_dtypes": { "spec_in": "float16", "features": "float16", "pass_emb": "float16" },
  "output_dtypes": { "masks": "float16" },
  "audio": { "sep_n_fft": 2048, "sep_hop": 441, "window": "hann" },
  "model": {
    "is_iterative": true, "inputs": 2, "outputs": 2,
    "refinement_passes": 3, "default_passes": 1,
    "stems": ["vocals"], "stem_channel_index": { "vocals": 0 },
    "pass_embeddings_file": "pass_embeddings.bin",
    "pass_embeddings_shape": [3, 512], "pass_embeddings_dtype": "float32"
  },
  "files": [
    { "path": "separator.onnx", "bytes": 180000, "sha256": "..." },
    { "path": "separator.onnx.data", "bytes": 130000000, "sha256": "..." },
    { "path": "pass_embeddings.bin", "bytes": 6144, "sha256": "..." }
  ]
}
```
*(Für `v1-Small` gilt `pack_role: "combined"`, `requires_encoder_pack_id: null`, `stems: ["drums", "bass", "other", "vocals"]`, `stem_channel_index: {"drums":0,"bass":1,"other":2,"vocals":3}`.)*

### 7.2 Hosting, Download-Atomizität, Signierung & Resilienz
* **Hosting:** Versionierte Repos auf **Hugging Face Hub** (`resolve/<pinned-revision>/...`), jedes Pack enthält `LICENSE` und `LICENSE_PupuM2D`.
* **Atomarer Download-Manager:** Vor Start **mind. `2×` Pack-Größe freien Speicherplatz** prüfen; resumable HTTPS-Download in `*.part`-Dateien; **SHA-256-Check**; erst nach Erfolg atomares Umbenennen (`rename`) ins aktive Verzeichnis — niemals halb geladene Packs laden. Plus Offline-Import (`.zip`/`.tar`).
* **Signierung:** macOS Developer ID + Hardened Runtime + `notarytool` + Stapling; Windows Authenticode (`x64` & `arm64`). 100 % lokale Inferenz, keine Telemetrie.
* **OOM-/Fehler-Resilienz:** Vor `load()` freien Speicher gegen `estimatedPeakRamMB` prüfen; bei Fehler knacksfreier Bypass auf die PDC-Dry-DelayLine.

---

## 8. Qualitäts- und Abnahmekriterien (Testmatrix)

| Gate | Kriterium |
|---|---|
| **DSP-Parität** | C++-DSP vs. PyTorch auf 20 `MUSDB18-HQ/test`-Ausschnitten (inkl. `44.1 / 48 / 96 kHz` Resampling-Goldvektoren): **`>= 70 dB` SNR** |
| **Encoder-Parität** | **`FP16`: `>= 40 dB` Feature-SNR (`cos >= 0,9995`)**; **`FP8`: `>= 21 dB` (`cos >= 0,996`)**; **`W8A16/INT8`: `>= 18 dB` (`cos >= 0,993`)** vs. PyTorch `bf16` |
| **End-to-End cSDR** | Auf **20 `MUSDB18-HQ/test`-Songs** (30 s aktiv + 2 Voll-Songs): `FP16`/`FP8` **`Δ med-cSDR <= 0,10 dB`**, `W8A16`/`INT8` **`Δ med-cSDR <= 0,30 dB`** vs. PyTorch `bf16` |
| **Stabilität (Edge Cases)** | `1`, `1000`, `132423`, `352800` Samples, **reine Stille (`0.0`, testet `RMSNorm`-`eps`!)**, **Full-Scale/High-Amplitude (testet `FP16`-`sum(x^2)`-Overflow!)**, Mono `1-in/1-out` & `1-in/2-out`, Host-SR `44.1/48/96 kHz`, Seek/Loop/Transport-Reset, `isNonRealtime()`-Bounce + Tail-Ausgabe (`getTailLengthSeconds()`): **0 `NaN`/`Inf`**, 0 Klicks, 0 Phasenfehler, **0 Audio-Leaking** bei 2 parallelen Instanzen |
| **DLL-Koexistenz (Win)** | Zwei verschiedene `onnxruntime.dll`-Versionen im selben Test-Host ohne Symbol-Kollision / Crash |
| **Performance (Hypothese → Messung in Phase 3)** | Ziel für `Standard-Live-Profil` (`14 s` PDC): `t_chunk < 6,0 s` (Laptops voraussichtlich `v1-Small`; Desktop-GPUs zusätzlich `v1-Large 1-pass`). *Bisher nur auf NVIDIA Blackwell N1X (Triton FP8) gemessen: `v1-Small` 26,8× RT, `v1-Large` 1-pass `vocals` 8,8× RT.* |
| **DAW-Validierung** | `pluginval` (strictness 10), `auval`, ASan/TSan (0 Allokationen/Locks in `process`), Host-Scan `< 100 ms`, 30-min-Soak-Test in **Reaper, Ableton Live, Cubase, Logic Pro** |

---

## 9. Verbindlicher Umsetzungsplan

1. **Phase 1 — Export- & Paritäts-Toolchain (`stem-fission`-Repo, Python):**
   * Export-CLI für `encoder` *(inkl. `FP32`-`LayerNorm`/`RMSNorm` & verifizierter Zeit-Interpolation `[1, L, 1024, 200] @ [200, 800]`)* und `separator` *(externes `pass_emb`, eingefrorenes RoPE, 4D-`attn_mask`, Zero-Pad `800→801`, **`FP32`-`RMSNorm`**)*.
   * **Tier-1-Ziele (v1.0):** `onnx-fp16` *(External Data)*, **`onnx-modelopt-fp8`**, **`onnx-qnn-w8a16`** (`AIMET` + `O=3` + `EPContext`), **`coreml-fp16` / `coreml-w8a16`** (`coremltools.optimize`, macOS-Runner → `.mlmodelc`). *(Tier-2-Hooks für `nvfp4-hybrid`, `NNCF`, `Quark`, `qnn-w4a16`, `coreml-a8w8` über dasselbe Manifest-Schema vorbereitet.)*
   * Vollständiges **`manifest.json` v1** (Shared-Encoder + Separator-Packs, `input_dtypes`/`output_dtypes`, SHA-256, `LICENSE`/`LICENSE_PupuM2D`), HF-Upload-Skript und **DSP-Goldvektoren** (`44.1 / 48 / 96 kHz`).
   * Automatisierter Verifikations-Runner auf `MUSDB18-HQ/test`.
2. **Phase 2 — C++20 DSP Core & `IModelBackend` (`stem-fission-vst`-Repo):**
   * Resampler (`sinc_interp_kaiser`), Downmix (`mean`/`loudest_channel`), Slaney-Mel, STFT/iSTFT (`vDSP`/`pocketfft`), Mono/Stereo, PDC-Dry-DelayLine, `getTailLengthSeconds()`, Short-Chunk-Handling, `ModelPackManifest` v1 Loader (HF-Hub, atomarer `.part`-Download, Disk-Space-Check, SHA-256, Offline-Import).
   * GoogleTest-Suite gegen PyTorch-Goldvektoren.
3. **Phase 3 — Native Backends & Hardware-Gates (`stem-fission-vst`-Repo):**
   * `CoreMLBackend.mm` (macOS `arm64`, macOS-Runner/Gerät) inkl. ANE/GPU-Residency-Check (Kontingenz: `ggml-metal`).
   * `OrtBackend.cpp` (`win-x64`: `NvTensorRtRtx` / `OpenVINO` / `DirectML` / `CPU`; `win-arm64`: `QNN` / `DirectML` / `CPU`) inkl. `ISessionTransaction`, `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR`, persistentem Engine-/Context-Binary-Cache und DLL-Koexistenztest.
   * Headless-C++-Benchmark-CLI auf echten Zielgeräten (M1/M2 Base, RTX 4060/4070, Snapdragon X Elite).
4. **Phase 4 — MIT Plugin-Shell (`stem-fission-vst`-Repo):**
   * `CLAP` + `clap-wrapper` (`VST3` / `AUv2` / optional `ARA2`) mit minimalem MIT-UI (`Dear ImGui`/native View), Lock-Free SPSC-Pipeline, `isNonRealtime()`-Synchronmodus, Transport-Reset, `ISessionTransaction`, graceful Bypass auf Dry-DelayLine.
   * CI-Build-Matrix (`win-x64`, `win-arm64`, `osx-arm64`), `pluginval`/`auval`, ASan/TSan, 2-Instanzen-Test, Soak-Tests.
5. **Phase 5 — Release-Packaging & Distribution (beide Repos):**
   * `stem-fission`: Versionierte Shared-Encoder- & Stem-Packs auf **Hugging Face Hub**.
   * `stem-fission-vst`: Signierte/notarisierte Installer (GitHub Releases, Apple Developer ID & Authenticode) mit gepinnten HF-Revisionen.

---

## 10. Verbleibende Risiken & Entscheidungen

1. **Plugin-Format-Basis (beide MIT):** Direktes **Steinberg VST3 SDK ≥ 3.8.0 (MIT)** vs. **`CLAP` + `free-audio/clap-wrapper` (MIT)** — empfohlen ist **`CLAP` + `clap-wrapper`**, da man `CLAP`, `VST3` und `AUv2` (inkl. `ARA2`-Pfad auf macOS) aus einem einzigen MIT-Codebaum erhält.
2. **EP-Redistribution unter MIT:** `onnxruntime` selbst ist MIT; vor dem Bundling proprietärer Vendor-EP-DLLs (`NvTensorRtRtx`, `QNN`/QAIRT) deren jeweilige Redistribution-EULA prüfen — MIT verhindert zumindest jeglichen GPLv3-Konflikt.
3. **Default-Pack & Hardware-Freigaben:** Vor Release auf realen Zielgeräten (M1/M2 Base, RTX 4060/4070, Snapdragon X Elite) messen, welche Packs `< 6,0 s` (Live-PDC) schaffen.
4. **Cross-Platform-CI:** macOS-Runner (für `xcrun coremlcompiler` + Notarisierung) und Windows-x64-/ARM64-Runner (inkl. QAIRT SDK für `QNN`) frühzeitig einplanen.
5. **HF-Hub-Derivatbedingungen:** Vor öffentlichem Upload konvertierter Packs (`ONNX`, `CoreML`) die Weitergabebedingungen von `facebook/stem-fission` und `PupuM2D` prüfen (`LICENSE` + `LICENSE_PupuM2D` stets beilegen).
