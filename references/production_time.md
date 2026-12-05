# Production Time (`v3.4.0`, Full-Series Release — Full Dubbing + Watermark + Subtitles)

> **Release rule:** 1 published video = **1 FULL series** (`deliverables/final_<series>_full_vi.mp4`, e.g. 80–134 episodes ≈ 90–145 min).
> Working batches (`units/*`, ~10 episodes each) are internal processing slices only.

## 1. Forensic Baseline (`v2.7.0`) vs `v3.0.0` Redesign

Measured bottlenecks on a real 13-unit / 134-episode `1080×1920` production run on Windows 11 + NVIDIA RTX 2060 (6 GB VRAM):

| Bottleneck | Measured in `v2.7.0` | Fixed in `v3.0.0` (`SPEC_V3.md`) | Measured / Target Impact |
|---|---|---|---|
| **Serial GPU lock** | 33 lock waits = **343.6 min** (max **78 min** single wait); 26+ cold model loads | Replaced single-lock serialization with 512 MB-unit `ap.gpu_slot` (`10` slots on RTX 2060: `whisper(5)+demucs(2)+vieneu(2)=9` run concurrently) + warm multi-unit `batch-separate`, `run_asr_and_scan --units`, `batch-all` | Zero serial GPU lock pileups; models load **ONCE** per batch |
| **Stage 3 VieNeu TTS** | Cold-started 13+ times across units; post-synthesis clause slicing chopped words | Single in-process CUDA `infer_batch(16)` (`4.23s` for 16 sents, `RTF 0.127`, `498 MB` VRAM on RTX 2060) + indivisible utterance placement + global `tts_sent/` & `rb_stretch/` cache | Zero mid-word chops; `cmd_dub` fails fast (`exit 2`) before `cmd_mix` (saving ~28 min across 15 overflowed runs) |
| **Stage 3 DSP Mix** | **113.8s/unit** avg (8 STFT/iSTFT passes + Python `follow_hold()` loop + `ffmpeg` pipe `lufs()`) | PyTorch Welch `spectral_profile_fast()` + anti-denormal `sosfilt` + in-RAM BS.1770-4 `lufs()` + C-speed chunked `follow_hold()` + PyTorch CPU `torch.stft`/`torch.istft` (`scipy.fft` fallback) combined synthesis | **`11.56s`** measured on 10-min (`600s`) 48 kHz stereo (**9.8× faster**; `dub_snr_speech_db_median = 17.4 dB`, `p10 = 16.48 dB`) |
| **Stage 3 Master** | Legacy 192 kHz 2-pass `loudnorm` (`115.4s`) | Native 48 kHz `acompressor` + `ebur128` + `alimiter` (`master_mode="fast"`) | **`~4.1s`** (**28× faster**) |
| **Stage 4 Hardware Render** | **154.7s/unit** (`8.75s` on 30s 1080p30 slice due to dual `-framerate 30 -loop 1` CPU `overlay`) | Pre-composited top-band RGBA PNG (`wm_overlay/` cache) + `hwupload_cuda` + `overlay_cuda` (or single static `overlay` fallback), lock-free parallel (`AICN_MAX_RENDER_JOBS=2`) | **`2.87s` / 30s** (`10.5×` RT, **3.05× faster** with `overlay_cuda`); **`3.90s` / 30s** (`7.7×` RT single CPU `overlay` fallback) |
| **Stage 5 QA Extract** | Sequential under `media.lock` | Hardlink `.staging_render.mp4 → .staging_final.mp4` (`0 B`) + 4-worker parallel extract, lock-free | **~3–4s** per unit |

## 2. Measured `v3.3.0` → `v3.4.0` Stage 1 Hybrid, ROI v1.1 & Structured Translation Benchmarks

### A. Stage 1 Hybrid OCR & Contact Sheet Baseline (`v3.3.0`, Tập 5 `unit_01`, `1920×1080`)

Measured on real 16.4-min (`986.71s`) Tập 5 `unit_01_ep001_010` (`1920×1080`) on Windows 11 + NVIDIA RTX 2060 (6 GB VRAM) + 24-thread Xeon:

| Stage 1 / QA Step | Legacy (`v3.2.0` Whisper-only) | `v3.3.0` Hybrid OCR + CAM++ + Contact Sheet | Impact |
|---|---|---|---|
| **Hardsub OCR (`ocr_hardsub.py`)** | `294.98s` full Whisper Pass 1 | **`62.52s` cold / `0.70s` warm cache** (`hwaccel=cuda` decode `37.05s`, 4w×2t RapidOCR `17.68s`, `471` spans) | **`4.7×` faster** + `100%` homophone accuracy (`麦乳精=2`, `卖乳精=0`) |
| **Micro-Whisper Gap Fallback** | Full multi-band Pass 2B over entire unit | **`16.62s`** (lazy Whisper load probing only `35` failing/`>=3s` unprobed gaps; `2` recovered + `36` certified non-speech) | Stage 1 Gate **`100.0/100` PASS** (`98.4%` cov, `2.55s` max gap) |
| **CAM++ Speaker Diarization** | Unclustered (`M1`/`F1` guessed in Stage 2) | **`6.64s`** embedding extraction (`471/471`, `4w×2t`) + **`5.02s`** parallel `speaker_portraits.jpg` (`12` spk / `36` tiles) | Persistent cross-unit `series_speaker_bank.json` (`21` clusters) |
| **End-to-End Stage 1 (`run_asr_and_scan --mode auto`)** | `~300s+` sequential after Demucs | **`71.24s`** (with pre-warmed OCR run **concurrently** alongside GPU Demucs in `run-series --phase prep`) | Stage 1 prep wall time cut **~4×** |
| **Visual Audit / QA Reads** | `12` individual `read_file` calls/unit | **`1` `read_file` call** on `3x4` `audit_contact_sheet.jpg` (`1980×992`, `378 KB`) / `qa_contact_sheet.jpg` | **`12×` fewer** agent image reads |

### B. Measured `v3.4.0` Upgrades (*Nhu Nhu* Tập 2 `unit_01_ep081_090`, `1080×1920`, `473.7s`)

| `v3.4.0` Upgrade | `v3.3.0` Baseline | `v3.4.0` Measured | Impact |
|---|---|---|---|
| **Hardsub ROI v1.1 (`ocr-1.1`)** | `roi_h=610px` (`crop=960x550`), `ocr_s=91.75s` (leaked static disclaimer `"影视效果 内容虚构 无不良导向"`) | **`roi_h=120px` (`crop=960x106`), `ocr_s=10.09s`** (`43.36s` total wall, `162/162` recall, `0` disclaimer leaks, Units `02..N` hub ROI reuse in **`0.0s`**) | **`9.1×` faster OCR**, `5.2×` smaller crop, `0` disclaimer noise |
| **Stage 0 Modal `target_fps` Lock** | Only `target_resolution` locked; mixed `24/25fps` needed manual config | Unit 1 locks `target_resolution` + modal `target_fps` in `series_config.json`; Unit 2 auto-normalizes FPS | Eliminates mixed-FPS rebuilds across multi-unit series |
| **Pipelined Single-Warm-VieNeu `produce`** | Sequential `batch-all` -> then `render` (multiple cold loads or blocked render) | ONE `warm_tts_context()` across all units streaming `[AICN_UNIT_READY]` -> concurrent NVENC render + `gc.collect()` | Zero VieNeu cold-reloads + immediate per-unit render overlap |
| **3-Tier `aicn_translate.py` + `gemini-4-hydrogen-low`** | Ad-hoc scratch scripts / expensive high-tier editing 3,000-line JSON | `~54s` live end-to-end (`prep` `6.1 KB` context + 3 chunks -> `apply`/`patch` -> **`100.0/100 PASS`**, `161/161` IPA, `0` CJK/budget errors) | Cheap models achieve `100/100` Stage 2 reliably |

## 3. Measured Hardware Benchmark Reference Points (`v3.0.0–v3.3.0`)

- **VieNeu-TTS v3 Turbo CUDA `infer_batch(16)` (RTX 2060 6 GB):** `4.23s` for 16 sentences (`RTF 0.127`, `3.78 sent/s`, peak VRAM `498 MB`).
- **Stage 3 Single-STFT DSP Mix (10-min `600s` 48 kHz stereo benchmark):** **`11.56s`** wall time (**9.8× faster** than `113.8s` in `v2.7.0`, `dub_snr_speech_db_median = 17.4 dB`, `p10 = 16.48 dB`, `orig_vocal_atten_db_median_during_dub = -15.36 dB`, `min = -24.0 dB`).
- **Stage 4 Render Speed (RTX 2060 1080p30, 30s real slice):** `2.87s` (`10.5×` realtime) with `overlay_cuda`, `3.90s` (`7.7×` realtime) with single static CPU `overlay` vs `8.75s` (`3.4×` realtime) in `v2.7.0`.
- **Stage 4 Output File Size & Visual Quality (Apple Silicon VideoToolbox 60s 1080p30 slice, `1.01 Mbps` HEVC source):**
  - `h264` (`-q:v 58`, default + dual watermark): `19.00 MB / 60s` (`≈ 1.86 GB / 100 min`, SSIM `0.988`).
  - `hevc` (`-q:v 60 -tag:v hvc1` + dual watermark): `14.40 MB / 60s` (`≈ 1.41 GB / 100 min`, SSIM `0.987`).
  - `h264_high` (`5000k` ABR, legacy): `37.40 MB / 60s` (`≈ 3.65 GB / 100 min`, SSIM `0.991`).
  - No watermark (`-c:v copy -sn`): stream-copy completes in seconds (preserves source bitrate).

## 4. Incremental Edits After Release (Per Affected Batch + ~3s `merge-series`)

| Change | Typical Time | Work Performed |
|---|---|---|
| Reword external `.srt` (`sub_text` only) | ≈ `0.1 min` | `validate_bilingual_script.py` → `aicn_audio.py dub` (100% cache hit, rewrites `subtitles_full.srt`) → `verify` → `merge-series` (0 TTS, 0 mix, 0 render) |
| Change one dubbed line (`tts_text`) | ≈ `1–1.5 min` | 1 VieNeu utterance + 1 `rubberband` (all other lines hit `tts_sent`/`rb_stretch` cache) → `< 12s` `mix` → `~4s` `master` → 1 fast hardware `render` → QA → `merge-series` |
| Tune `config/audio_mix.json` only | ≈ `0.5 min` + render | `< 12s` `mix` → `~4s` `master` → `verify` → 1 fast hardware `render` → `merge-series` |
| Change codec or `--brand-dir` | `render` + QA | Global `wm_overlay` composited once → 1 fast hardware `render` (or instant `-c:v copy` if unbranded) |
| Rename/move unit or series hub | **Seconds** (100% cache hit) | `content_hash.db` hashes content once at new path; `stage_N_gate.json` (`schema_version: "3.0"`) stays valid |
