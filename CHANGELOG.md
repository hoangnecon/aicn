# Changelog

## 3.4.0 (2026-12-05)
- **Subtitle ROI Calibration v1.1 (`ocr-1.1`), Stage 0 Modal `target_fps` Lock, Pipelined Single-Warm-VieNeu `produce` & Structured 3-Tier Translation Architecture:**
  - **Subtitle ROI Calibration v1.1 + Static Disclaimer Auto-Exclusion (`scripts/ocr_hardsub.py`, `scripts/aicn_platform.py`, `scripts/run_asr_and_scan.py`, `scripts/aicn.py`):**
    - Upgraded `OCR_PIPELINE_VERSION` to `"ocr-1.1"` with bottom-45% (`y_scan0 = int(h * 0.55)`) sampling, `classify_static_and_dynamic_boxes()` (canonical disclaimer patterns + split-box / fuzzy `>= 0.70` persistence `>= 40%` frames + `±6px` band sweep), and `select_dialogue_band()` (median-anchored clustering, `(unique_dynamic_texts, total_hits)` scoring, 2-line companion inclusion, strict `>= 6px` static clearance, `min(max(120, int(3.8 * med_h)), int(0.24 * h))` cap, even rounding in bounds).
    - Added hub-level `<hub>/config/subtitle_roi.json` persistence (`load_hub_subtitle_roi` / `save_hub_subtitle_roi` under `ap.file_lock` protecting `"manual"` overrides) for `0.0s` `reused_from_hub=True` calibration on Units `02..N`, manual `--roi y0,h` override (`stage1_asr_key(..., roi=...)` isolated), atomic 2×2 visual proof `frames/audit/roi_calibration.jpg` (`render_roi_calibration_proof`), and defensive `strip_static_disclaimer_text()` in both `extract_ocr_spans` and `vocal_gate_ocr_spans`.
    - Measured live on 9:16 *Nhu Nhu* Tập 2 `unit_01_ep081_090`: **`roi_h` dropped from `610px` to `120px`** (`crop=960x106`), **`ocr_s` dropped `9.1×` from `91.75s` to `10.09s`**, **`162/162` recall**, and **`0` leaked disclaimer lines**.
  - **Stage 0 Modal `target_fps` Auto-Lock (`scripts/init_workspace.py`):**
    - Added `compute_modal_fps()` (mode across `episodes_manifest` with `r_fps` tie-break, exact `23.976`/`29.97` preservation vs integer lock) and locked series-wide `target_fps` alongside `target_resolution` in `<hub>/config/series_config.json` under `ap.file_lock(.series_config.lock)`. Single-video normalization runs `scale+pad` only on `diff_res` and `fps=` on `diff_fps` with clean `libx264` fallback.
  - **Pipelined Single-Warm-VieNeu `produce` & Low-Peak-RAM Hygiene (`scripts/aicn_audio.py`, `scripts/aicn.py`):**
    - Added `warm_tts_context()` holding ONE warm VieNeu CUDA session across all units in `cmd_batch_all` while a bounded CPU finisher (`AICN_AUDIO_MIX_WORKERS`, default `2`) streams `[AICN_UNIT_READY]` / `[AICN_UNIT_FAILED]` markers incrementally without blocking healthy units, plus explicit array `del` + `gc.collect()` in `cmd_mix`, `cmd_master`, `_run_audio_checks`, and `_finish_plan`.
    - `aicn.py run-series --phase produce` streams `batch-all` via `subprocess.Popen` (`PYTHONUNBUFFERED=1`) and dispatches NVENC `render + verify-render + qa-extract` immediately upon `[AICN_UNIT_READY]` concurrently with remaining `batch-all` units.
  - **Structured 3-Tier Translation Architecture (`scripts/aicn_translate.py`) & Live Cheap-Model Proof:**
    - Built `outline-input`, `prep`, `apply`, and `patch` subcommands: `<hub>/config/series_context.json` (`story_arc`, `pronoun_shifts`, per-unit `summary`/`active_cast`, rolling 5-cue `tail_cues`), compact `02_translator_context.md`, chunked 9-column worksheets (`55` cues/chunk + `5`-cue `# CONTEXT_OVERLAP`) with exact Stage 3 `avail_s`/`max_syl`/`impossible_slot`, deterministic auto-hygiene (`...`→`…`, `,,`→`, `, speaker aliases, `<en>` wrap, 100% `"Trúc Ly"`), `[DROP]`/`[MERGE_PREV]` guards, and surgical `02_translation_fixlist.json` + `patch` loop.
    - Verified live with `gemini-4-hydrogen-low` on *Nhu Nhu* Tập 2 `unit_01_ep081_090`: **`100.0/100 PASS`** in **`~54s`** (`161` kept + `1` `impossible_slot` `#93` dropped, `161/161` IPA PASS, `0` CJK/pacing errors, `100.0%` acoustic coverage).

## 3.3.0 (2026-12-05)
- **Hardsub OCR-First Hybrid Stage 1 (`ocr-1.0`), CAM++ Cross-Unit Diarization (`diar-1.0`), `3x4` Contact Sheet Visual QA & 4 P0 Bottleneck Fixes:**
  - **Hardsub OCR-First Extraction (`scripts/ocr_hardsub.py`, `ocr-1.0`):**
    - Fast bottom-35% ROI detector (`detect_hardsub_roi`), NVDEC `-hwaccel cuda` decode with transparent CPU fallback (`extract_visual_runs`), stroke-outline differencing (`subtitle_stroke_mask` + `mask_iou >= 0.60`, selecting the highest-stroke-density center frame per run), CPU-capped parallel RapidOCR (`<= 4` workers × `intra_op_num_threads=2`, `det_limit_type="max"`, `det_limit_side_len=640`, `use_cls=False`, `width_height_ratio=-1`), progressive/bouncing subtitle coalescing (`coalesce_ocr_spans`), and pure content-SHA-256 caching (`<global_cache>/ocr_hardsub/`).
    - Measured on 16.4-min Tập 5 `unit_01`: **`62.5s` cold / `0.70s` warm cache** (vs `294.98s` legacy Whisper = **`4.7×` speedup**), `471` spans, `100%` homophone accuracy (`麦乳精=2`, `卖乳精=0`).
  - **CAM++ Speaker Diarization & Series Speaker Bank (`scripts/speaker_diar.py`, `diar-1.0`):**
    - Thread-capped parallel `sherpa-onnx` CAM++ extractor (`4` workers × `2` threads = `6.64s` for `471` cues on `unit_01`), two-stage cosine clustering (`thresh=0.55`), relocation-safe cross-unit `series_speaker_bank.json` (`reconcile_with_series_bank`, greedy 1-to-1 matching + idempotent per-unit weighted centroids), parallel `frames/audit/speaker_portraits.jpg` (`5.02s`), and graceful fallback when `sherpa_onnx`/model unavailable.
  - **Stage 1 Hybrid Integration (`scripts/aicn_platform.py`, `scripts/run_asr_and_scan.py`, `scripts/aicn.py`):**
    - Added `--mode auto|ocr|whisper` (default `auto`) with isolated `stage1_asr_key` mode separation, `vocal_gate_ocr_spans`, `find_hybrid_micro_whisper_gaps` (covering failing acoustic bursts AND `>= 3.0s` unprobed vocal runs), lazy Whisper loading (`run_micro_whisper_gap_fallback` probing `35` gaps in `16.62s`, certifying `36` non-speech intervals), `BatchedInferencePipeline` fallback (`detect_whisper_batch_size`: `8` on 6 GB, `16` on `>= 10` GB, `4` on CPU) when `has_hardsub=False`, and concurrent `Demucs (GPU) || OCR (CPU+NVDEC)` in `aicn.py run-series --phase prep`.
    - End-to-end `unit_01` Stage 1 Gate: **`100.0/100` PASS** (`71.24s` total, `98.4%` acoustic coverage, `2.55s` max unprobed vocal gap, `470/470` segments diarized).
  - **`3x4` Contact Sheet Visual QA (`scripts/extract_audit_frames.py`, `scripts/composite_and_verify.py`, `scripts/verify_stage_1.py`, `scripts/verify_stage_5.py`):**
    - Added orientation-aware `build_contact_sheet()` generating labeled `3x4` `frames/audit/audit_contact_sheet.jpg` (`1980×992`) and `frames/qa/qa_contact_sheet.jpg` (`12×` fewer `read_file` calls), SHA-256 verified in both manifests and gates while remaining 100% backward compatible with legacy manifests.
  - **4 P0 Bottleneck Fixes (`scripts/init_workspace.py`, `scripts/aicn_audio.py`, `scripts/validate_bilingual_script.py`, `scripts/hg_tool.cjs`):**
    - (a) Automatic series-wide `target_resolution` lock on Unit 1 + Stage 0 auto-normalization on mismatched units (preserving `target_fps` and `aresample` concat resync).
    - (b) `compute_safe_dub_gain_db()` auto-clamping `lv_eff` / `dub_gain` on loud vocals so `-14 LUFS` mastering preserves `original_present >= -6.0 dB` while passing `dub_snr >= 10.0 dB`.
    - (c) Tightened Stage 2 `1–2`-syllable VieNeu duration floor (`0.52s` / `0.68s`) and short-tempo headroom (`max_tempo_short - 0.10`) to catch tight overflows before Stage 3.
    - (d) Per-episode 3× auto-retry (`--retries 3`, exponential backoff + `UpstreamSdkClient.invalidate`) on transient `hg_tool.cjs download` errors.
  - **Tests:** Expanded regression suite to `149` passing tests (`test_ocr_hardsub.py`, `test_speaker_diar.py`, `test_stage1_hybrid.py`, `test_contact_sheet_qa.py`, `test_p0_bottleneck_fixes.py`).

## 3.2.0 (2026-11-29)
- **Broadcast-Clean Anti-Distortion DSP (`aicn-audio-3.2`), Unified Multi-Band Audit (`asr-4.2` / `wf-4.2`) & True Content-Verified Hash Cache:**
  - **Zero-Zipper `voice_chain()`, Float64 SOS & Smoothed Single-STFT Mix (`scripts/aicn_audio.py`):**
    - Replaced 100 Hz block-stepped gain (`g_blk.repeat(480)`, which caused `-53.5 dB` intermodulation sidebands and `26.9×` block-edge discontinuities) with a 5 ms-hop soft-knee compressor (`-18 dBFS`, knee `6 dB`, ratio `2.5:1`) linearly interpolated per sample (`900/1100 Hz` sidebands dropped ~75 dB to `-129 dB`, discontinuity ratio `0.3×`), balanced presence/sibilance EQ (`+1.5 dB @ 2.8 kHz`, `-2.0 dB @ 7.5 kHz`), and `float64` SOS filtering (`_sosfilt_parallel`, `apply_hp_lp`).
    - Added raised-cosine log-gain frequency smoothing across STFT band boundaries (`_band_smooth_matrix` / `_band_gain_to_bins`, smoothing the `16.00 dB/bin` cliff down to `<= 3.5 dB/bin`), and raised the single-STFT ceiling in `cmd_mix()` from `60s` to `900s` on `>= 8 GB` RAM hosts (`1.59×` faster, eliminating redundant 2× STFT passes on normal units).
    - Upgraded `premaster_48k.wav` from `PCM_16` to `PCM_24` with smooth local `_soft_limit()` (eliminating whole-track gain collapse on transient spikes) + `_peak_guard_tts()` in `presynth()`.
  - **4× Oversampled True-Peak Mastering & Hard `audio_clean_no_clip` Gate (`scripts/aicn_audio.py`, `scripts/verify_stage_3.py`):**
    - Upgraded `cmd_master()` (`fast` mode) to `aresample=192000,alimiter=limit=...:level=false:attack=5:release=60:asc=true,aresample=48000`, holding inter-sample true peaks strictly within `<= -0.8 dBTP` (measured `-2.11 dBTP` at `-13.97 LUFS`, `0` clips, `13.43 dB` crest on realistic `-10 LUFS` Hongguo sources).
    - Added in-RAM `measure_master_quality()` (LUFS + 4× oversampled dBTP + clipped sample count + DC offset + crest factor + squashed ratio + 9-band post-master spectral profile), removing a redundant `ffmpeg ebur128` subprocess pass in `cmd_verify()`, enforcing hard `audio_clean_no_clip` in Stage 3 verification (with `skip_utt_wav_read` avoiding duplicate `utt_*.wav` disk reads), and surfacing post-master spectral & anti-distortion metrics in `03_mix_report.json` and `03_pacing_and_audio_report.md`.
  - **True Content-Verified Hash Cache & Single-Source Version Constants (`scripts/aicn_platform.py`, `scripts/run_asr_and_scan.py`, `scripts/aicn_audio.py`):**
    - Unified `ASR_PIPELINE_VERSION = "asr-4.2"`, `WAVEFORM_CACHE_VERSION = "wf-4.2"`, and `AUDIO_VERSION = "aicn-audio-3.2"` in `aicn_platform.py`, fixing the `asr-4.0` vs `asr-4.1` `stage1_asr_key` drift.
    - Upgraded `content_sha256()` with a 3-region (head/mid/tail 64 KiB) BLAKE2b-128 content fingerprint stored in `stat_hash.fp` + bounded in-process RAM cache (detects same-size/same-mtime in-place byte mutations while speeding up 100 cached lookups `4.9×` from `154.9 ms` to `31.7 ms` with zero lingering SQLite handles on Windows).
    - Added `TTS_ENGINE_TAG` and `RB_STRETCH_VERSION` to `_dub_cache_key()` and eliminated raw float PCM re-hashing in `_assemble_unit_dub()`.
  - **Stage 1 Multi-Band High-Formant Alignment & Global Waveform Cache (`scripts/analyze_voice_waveform.py`):**
    - Vectorized `compute_voice_mask_and_bursts()`, upgraded `_bandpass_in_ram()` to `float64` SOS, aligned high-formant child/female voice ZCR ceiling (`<= 0.58`) with Pass 2B, persisted waveform `.npy` features in `global_cache/waveform/` (`0.06s` cross-unit hits without `ffmpeg`), and replaced the redundant 2nd `ffmpeg -af dynaudnorm` decode with in-RAM `_local_rms_norm()`.
  - **Regression Tests (`tests/test_v32_quality_and_cache.py`):** Added 8 targeted regression tests locking all DSP, spectral, master-quality, and hash-cache contracts (`114/114` unit tests passing).

## 3.1.1 (2026-11-26)
- **Stage 1 Multi-Band ASR Overhaul (`asr-4.1` / `wf-4.1`), Honest Non-Speech Gate, On-Demand `rubberband` (`base_tempo=1.0`), Single House Voice `"Trúc Ly"` & Modal Resolution Normalization:**
  - **Pass 1 & Bounded `O(1)` Multi-Band Pass 2B (`scripts/run_asr_and_scan.py`, `scripts/analyze_voice_waveform.py`):**
    - Switched Pass 1 mix to `88% vocals.wav + 12% 300–3400 Hz mid-formants` with tighter Silero VAD (`threshold=0.35`, `max_speech_duration_s=12.0`) plus single-batch pure-`vocals.wav` hallucination rescue so opening animal barks/SFX never swallow 30-second dialogue chunks into YouTube hallucinations.
    - Raised intra-utterance pause bridging in `detect_uncovered_multiband_gaps()` from `< 0.25s` (`5` hops) to `0.35s` (`8` hops) with consonant-onset backtracking (keeping `>= 0.10s` separation from neighbor SFX/barks) so 2-clause short lines (e.g. `“说吧，哪疼”`) stay intact without gluing onto adjacent barks.
    - Eliminated the hidden `O(N)` per-cluster `raw_clean` loop in `fuse_and_refine_multiband_candidates()` (now 1 batched pass), ordered clean harmonic vocal slots ahead of noisy/SFX slots inside the same `<= 22s` stitched buffer (`0.85s` separator + RMS-controlled gain), and rescued short high-`voc_rms` / high-word-probability clauses from Whisper's 30s-window `no_speech_prob` inflation.
    - Removed unconditional `verified_non_speech_gaps` rubber-stamping: unrecovered loud vocal bursts with borderline speech tokens are tracked in `unrecovered_vocal_gaps` (alongside `encoder_calls`) so Stage 1 waveform audit never masks missed speech.
  - **On-Demand `rubberband` Bypass (`scripts/aicn_audio.py`):**
    - Changed `DEFAULTS["base_tempo"]` from `1.08` to `1.0`: utterances that naturally fit their slot (`raw_dur <= avail`) bypass `rubberband` completely (`0` subprocess spawns, `100%` untouched `VieNeu v3 Turbo` waveform); `rubberband -3 -F` runs strictly when `req_tempo > 1.005`. Recorded synthesized `"voice"` and `"speaker"` per utterance in `03_dub_sentences.json`.
  - **Mandatory Single House Voice `"Trúc Ly"` (`rules/AGENTS.md`, `skills/*`, `scripts/init_workspace.py`, `scripts/aicn.py`):**
    - Locked `"Trúc Ly"` as the mandatory single house voice across 100% of characters and cues by default; `aicn.py audit` raises a `critical` failure on any non-`"Trúc Ly"` voice unless `"allow_multi_voice": true` is explicitly configured.
  - **Series-Wide `target_resolution` & Modal Mixed-Episode Normalization (`scripts/init_workspace.py`, `scripts/aicn.py`):**
    - Added modal `(width, height)` selection when normalizing mixed-aspect raw episode batches and `target_resolution` enforcement across unit renders and `merge-series`.

## 3.1.0 (2026-11-26)
- **Multi-Provider Plugin Packaging & Intent-Driven `/aicn-*` Command Suite:**
  - Converted `aicn` from 6 loose scattered skill folders (`vendor/*`) into a single unified multi-provider plugin (`~/.gemini/config/plugins/aicn`) shipping standard manifests for **Google Antigravity** (`plugin.json` + `assets/logo.svg` + `rules/AGENTS.md`), **Claude Code** (`.claude-plugin/plugin.json`), **Cursor** (`.cursor-plugin/plugin.json`), **OpenAI Codex** (`.codex-plugin/plugin.json`), and **Gemini CLI** (`gemini-extension.json` + `GEMINI.md`).
  - Consolidated all 17 Python/Node engine & stage scripts into `scripts/` and all 16 reference manuals into `references/` (retiring `vendor/` and eliminating 12-folder duplication).
  - Replaced internal pipeline-plumbing skill names with **7 user-invocable intent-driven skills** authored to `superpowers:writing-skills` SDO standards: `/aicn-scout`, `/aicn-create`, `/aicn-script`, `/aicn-produce`, `/aicn-audit`, `/aicn-fix`, and `/aicn-clean`.
  - Added `aicn.py locate` (maps full-series `HH:MM:SS`, episode-local time, or accent-insensitive Vietnamese/CJK query to exact unit, cue, context window, and Stage 3 utterance telemetry) and `aicn.py audit` (100% read-only forensic validator checking chained gate signatures, CJK leaks, utterance tempo/overflows, mix compliance, A/V drift, and `stale_merge`).
  - Updated `install.ps1` and `install.sh` to install `~/.gemini/config/plugins/aicn`, set `AICN_HOME`, sync `aicn-*` commands into `~/.claude/skills/`, and retire legacy loose skill directories cleanly.

## 3.0.0 (2026-11-25)
- **Ground-Up Architecture Overhaul (`SPEC_V3.md`, `L-023`) — Concurrency, True Content-Addressed Caching, Audio Continuity, ASR Collar Dedup & Fast Hardware Render:**
  - **SQLite-WAL Content-Addressed Hash Store & Relocation-Safe Gates (`scripts/aicn_platform.py`, `cicd_gate.py`, `init_workspace.py`):**
    - Retired `FastHash` (`.cache/stat_hash.json`) and unlocked `global_stat_hash.json`; replaced with SQLite-WAL `<global_cache_dir>/content_hash.db` (`busy_timeout=15000`) backing `ap.content_sha256()`, `ap.hash_obj()`, `ap.global_cache_path()`, and unified single-source key builders (`stage1_asr_key`, `stems_key`, `tts_sent_key`, `rb_stretch_key`, `wm_overlay_key`, `render_key`). Moving or renaming any unit or series hub preserves 100% cache and gate hits.
    - Updated `cicd_gate.py` (`schema_version: "3.0"`, `workspace_slug`, workspace-relative POSIX artifact keys, atomic writes) and `init_workspace.py` (relative POSIX paths, `series_hub_rel`, `voice_dub`-only enforcement rejecting `sub_only`, clean unit/hub directory trees).
  - **VRAM-Aware Multi-Slot GPU Pool & Warm Multi-Unit Batching (`scripts/aicn_platform.py`, `scripts/aicn.py`, `run_asr_and_scan.py`, `aicn_audio.py`):**
    - Deleted serial machine-wide `gpu.lock` (which caused 343.6 min of lock waits on a 13-unit run) and serial `media.lock`; added crash-safe OS-locked 512 MB VRAM slot allocator `ap.gpu_slot(task, vram_mb, label)` (`RTX 2060 6 GB` = 10 slots: `whisper(5) + demucs(2) + vieneu(2) = 9 <= 10` execute concurrently, with `AICN_HELD_GPU_SLOTS` child inheritance and live `nvidia-smi` guard).
    - Added warm multi-unit batch modes (`aicn_audio.py batch-separate|batch-dub|batch-all --units ...` loading Demucs / VieNeu CUDA `infer_batch` ONCE, and `run_asr_and_scan.py --units ...` loading Whisper `large-v3` ONCE with background CPU audio pre-decoding) integrated into `aicn.py run-series --phase prep|produce`, plus lock-free parallel NVENC/VideoToolbox Stage 4 render + QA extraction.
  - **Indivisible Utterance Synthesis & Single-STFT C-Speed DSP Mixer (`scripts/aicn_audio.py`, `verify_stage_3.py`):**
    - Abolished `split_points()` and the `30ms` dead-silence pad trap (which caused 159 mid-word vowel chops, 125 `<150ms` glitch pieces, and 622 forced mid-sentence gaps across 5 forensic units). Continuous same-speaker clauses (`gap <= 0.12s`, `<= 3` clauses, `span <= 4.5s`) are grouped, trimmed with `5ms` guard + `10ms` cosine edge fades, stretched ONCE intact via `rubberband -3 -F -q` (`base_tempo=1.08`, `max_tempo=1.28`, `1.32` for `<=2`-syl) into elastic slack (`next_start - 0.05s`, `+1.20s` cap), cached globally in `rb_stretch/`, and placed ONCE intact onto `dub_voice_48k.wav` + `media/tts_segments/utt_NNNN.wav`. `cmd_dub` now fails fast (exit code `2`) BEFORE `cmd_mix` on any overflow.
    - Replaced 8 STFT/iSTFT passes + pure-Python `follow_hold()` loop (`113.8s/unit`) with PyTorch Welch `spectral_profile_fast()`, anti-denormal `sosfilt`, in-RAM BS.1770-4 `lufs()`, C-speed chunked `follow_hold()`, single `torch.stft` (`scipy.fft` fallback) per stem, and single combined linear `torch.istft` (**11.56s** measured on 10-min 48 kHz stereo, **9.8× faster**). Fixed Chinese vocal bleed by carving `V` (`base_vocal_db=-10.0`, `speech_vocal_dip_db=-16.0` on `300 Hz–5 kHz`, direct non-stacked floor clamp at `floor_vocal_db=-24.0`, `snr_vocal_db=14.0`) and gating `dub_snr_speech_db_median >= 10.0 dB` and `p10 >= 4.0 dB` strictly on `-15 dB` active voiced-syllable frames (`snr_on`; live VieNeu CUDA E2E verified `median = 22.03 dB`, `p10 = 12.72 dB`).
  - **Stage 1 Pass 1/2B Deduplication, Monotonic Alignment & Calibrated Stage 2 Budget (`vendor/video-asr-visual-audit`, `vendor/zh-vi-script-adapter`):**
    - Bumped to `asr-4.0` / `wf-4.0`: tightened Pass 1 VAD (`speech_pad_ms=80`) + RMS-guarded `>=1.0s` word-gap merging to prevent 1-CJK-char DTW orphans; added `+0.08s` outward protective collar + strict boundary clamping and token/containment deduplication in Pass 2B; removed `analyze_voice_waveform.py:842` overlap injection so all segments enforce `0.0 <= start[i] < end[i] <= start[i+1] - 0.02` (`dur >= 0.15s`), backed by hard Stage 1 checks in `verify_stage_1.py`.
    - Updated `validate_bilingual_script.py` to enforce zero overlaps and predict TTS fit via the calibrated 753-WAV duration model (`0.185*vi_syls + 0.22 + 0.32*en_words + 0.08*soft + 0.14*hard`) across both single cues and v3 utterance groups.
  - **Fast Stage 4 Hardware Render (`scripts/aicn.py`, `FF_RENDERER_VERSION = "v3-dub-wm-3.0"`):**
    - Pre-composites dual-corner branding PNGs ONCE into `<global_cache>/wm_overlay/<key>.png` (bounds-safe Pillow crop) and renders with `hwupload_cuda` + `overlay_cuda` (preserving exact non-mod-16/32 dimensions such as `1920x1080` & `1080x1920`, verified `dims_ok` in `verify-render`, measured `7.0×–10.5×` RT on RTX 2060 vs `8.75s / 30s` dual `-loop 1` in v2.7.0) with automatic single-static CPU `overlay` fallback (`7.7×` RT).
  - **Legacy Purge, Sourcing Hardening & Cohesive Docs:**
    - Deleted retired scripts (`apply_channel_branding.py`, `render_vertical_9x16.py`, `split_compiled_episodes.py`, `assemble_master_audio.py`, `synthesize_and_audit_pacing.py`), `cmd_tts_sync`, `01_zh_bbox_scan` / Style-B / `sub_only` remnants; fixed `dy_tool.py`, `hg_tool.cjs`, `aicn_radar.py`, `composite_and_verify.py`, `verify_stage_5.py`, `install.ps1`/`install.sh`; rewrote all 30 skill/reference/template docs cleanly for `v3.0.0`.

## 2.7.1 (2026-11-25)
- **Fix Windows Concurrent `_write_wav16` Race & 65× Lower-RAM Chunked STFT/iSTFT in Stage 3 Mix (`scripts/aicn_audio.py`, `L-022`)**:
  - Updated `_write_wav16()` to write per-PID/per-thread temp files (`{path}.{pid}.{tid}.part.wav`) with Windows `PermissionError` (`WinError 32`) race handling so identical clauses stretched concurrently in `ThreadPoolExecutor` never collide on the same `.part.wav`.
  - Replaced full-length `complex128` STFT/iSTFT allocations (`3.4–5.2 GiB` peak RAM on 20-minute units) in `spectral_profile()` and `cmd_mix()` with overlap-trimmed chunked STFT/iSTFT (`< 140 MiB` peak RAM), preventing multi-tab Windows `ArrayMemoryError` crashes (carried forward into `v3.0.0` via PyTorch C++ `band_power_chunked` + `mix_stems_chunked`).

## 2.7.0 (2026-11-25)
- **Poster Localization, `brand-poster` CLI & Updated Upload Caption Standard (`references/poster_and_caption_guide.md`, `scripts/aicn.py`, `SKILL.md`, `L-021`)**:
  - Added `references/poster_and_caption_guide.md` codifying the full Tier-2 `posters/` release packaging flow: pulling HD unshrunk Hongguo official posters (`~tplv-resize:1440:0.image` -> `official_poster_<slug>_zh.jpg`), standardized `9:16` vertical poster & `16:9` horizontal thumbnail localization prompt templates (compatible with user-generated external Flow / Nano Banana 2 / Gemini assets), and the updated 2-line upload caption format (`<Hook Title> <2 emojis> | Full N Tập` + `#daudonho #aishortfilmdrama ...`).
  - Added `aicn.py brand-poster --hub <hub> --input <raw_file> [--brand-dir <dir>] [--aspect auto|9x16|16x9|3x4] [--remove-star] [--delete-source]` to automatically archive `_raw`, resize cleanly to exact `1080x1920` / `1920x1080` / `1080x1440` (`_clean.png`), optionally inpaint the Flow/Imagen bottom-right corner star `✦`, and composite dual-corner channel branding (`_branded.png`).
  - Updated `SKILL.md`, `references/folder_contract.md`, and added `test_brand_poster_renames_resizes_and_brands_9x16_and_16x9` in `tests/test_aicn.py`.

## 2.6.2 (2026-11-25)
- **Fix Cross-Process `gpu.lock` Self-Deadlock in `run-series --phase prep` (`scripts/aicn_platform.py`, `scripts/aicn.py`, `L-020`)**:
  - Added thread-safe `ap.child_env_with_held_locks()` propagating only the calling thread's held locks via `AICN_HELD_LOCKS`, and updated `ap.file_lock(reentrant=True)` to honor inherited lock ownership across parent→child subprocess boundaries (fixing the `v2.6.0`/`v2.6.1` self-deadlock where `aicn.py run-series --phase prep` held `gpu.lock` while spawning `aicn_audio.py separate` / `run_asr_and_scan.py` which also requested `gpu.lock`).
  - Added cross-process regression test `test_file_lock_child_process_reentrant_no_deadlock` in `tests/test_aicn_platform.py` (`69/69` passing).

## 2.6.1 (2026-11-25)
- **Stitched Pass 2B Pre-Chop Hallucination Guard, Bloated-Span Exposure & Acoustic Gate Alignment (`asr-3.2`, `wf-3.2`, `L-019`)**:
  - **Stitched Pass 2B Anti-Hallucination Hardening (`run_asr_and_scan.py`, `asr-3.2`):**
    - Removed `initial_prompt` from all `vad_filter=False` Pass 2B calls (`_probe_band_clip`, `_probe_band_gaps_stitched`, and `_MlxWhisper` when `vad_filter=False`) so `large-v3` never parrots prompt fragments (`"普通话的句子"`, `"体中文"`) over pure BGM.
    - Checked `_is_hallucination(sg.text)` on the **full unchopped segment** *before* splitting `sg.words` across stitched gap slots (blocking chopped fragments like `"吝"` and `"镜与点点栏目"` from `"请不吝点赞 订阅 转发 打赏支持明镜与点点栏目"`), added word-probability (`>= 0.42`) + anti-bloat duration caps (`n_chars * 0.35 + 1.25s`), added a vocals-stem silence consensus guard against single-band BGM hallucinations, and recorded every probed gap in `verified_non_speech_gaps`.
  - **Bloated Pass 1 Tail Clamping & Smart Acoustic Gate Alignment (`analyze_voice_waveform.py`, `wf-3.2`):**
    - Clamped bloated Pass 1 spans inside `detect_uncovered_multiband_gaps()` to their densest `<= n_chars * 0.35 + 1.35s` window (and widened `is_full` ZCR up to `0.58` for loud `voc_rms > 0.035` high-pitched child vocals) so Pass 1 silence tails never hide adjacent dialogue before `--snap-and-split` shrinks them.
    - Aligned `analyze_waveform_and_clauses()` with Pass 2B's `< 1.0s` BGM breath-tick filter and wide steady-BGM-bridged bursts by checking active `voice_mask` hop coverage (`v_cov_ratio >= 0.65`) alongside `ov_ratio + non_speech_ratio`.
  - **Tests (`tests/test_stage1_multiband_asr.py`):** Added regression test verifying pre-chop stitched hallucination rejection, `no_prompt` enforcement on `vad_filter=False`, and bloated Pass 1 tail exposure (`68/68` unit tests passing).

## 2.6.0 (2026-11-25)
- **Machine-Wide GPU Lock, Persistent Global SHA-256 Caches, Stitched Multi-Gap Pass 2B (~15× Faster) & -50% WAV Disk Footprint (`L-018`)**:
  - **Machine-Wide Re-Entrant GPU Lock & Single-Process Stage 3 (`scripts/aicn_platform.py`, `scripts/aicn.py`, `scripts/aicn_audio.py`, `run_asr_and_scan.py`):**
    - Added `ap.machine_lock_dir()` + re-entrant `ap.gpu_lock()` (`~/.cache/aicn/locks/gpu.lock`) enforced directly inside Demucs (`cmd_separate`), Whisper (`run_multipass_whisper_asr`, with explicit VRAM release on exit), and VieNeu CUDA `presynth()`, preventing multi-series VRAM thrashing on 6 GB GPUs.
    - Fixed `aicn.py cmd_run_series` (`produce` previously ran CUDA `dub` under per-hub `cpu.lock` across 4 separate Python subprocesses): now executes `aicn_audio.py all` in 1 process and passes `--skip-waveform` in `prep` to avoid duplicate waveform passes.
  - **True Content-Addressed SHA-256 & Cross-Series Persistent Cache (`ap.global_cache_dir`, `ap.content_sha256`):**
    - Replaced brittle `abspath + mtime_ns` Stage 1 signatures with stat-indexed content SHA-256 (`ap.content_sha256`), persisting ASR + Pass 2B JSONs in `<project_root>/.cache/asr/<sha256>.json` (~40 KB/unit) and VieNeu sentence WAVs in `<project_root>/.cache/tts_sent/` (with automatic migration from legacy `<hub>/.cache/tts_sent`). Pruning a 15 GB series workspace no longer wipes ASR or TTS caches, and `stage1_key` is now synced into `build_state.json` for `aicn.py plan`.
  - **Stitched Multi-Gap Batching & Short-Pause Filter in Pass 2B (`asr-3.1`, `wf-3.1`):**
    - Added `_probe_band_gaps_stitched()`: packs consecutive uncovered gaps into `<= 22s` buffers separated by `0.65s` digital-zero barriers so 8–12 gaps decode in ONE 30s-padded Whisper encoder pass (~12–20× fewer GPU passes), plus filters `< 1.0s` inter-clause BGM/SFX breath ticks unless `vocals.wav` or telephony speech is clearly present.
  - **-50% WAV Disk Bloat & Clean-Up Overhaul (`aicn_audio.py`, `aicn.py`):**
    - Switched intermediate/cached WAVs (`vocals.wav`, `accomp.wav`, `tts_sent`, `rb_clause`, `dub_voice_48k.wav`, `premaster_48k.wav`) from `FLOAT32` to lossless `PCM_16` (`-96 dB` dynamic range, keeping `master_audio_48k.wav` at 24-bit `pcm_s24le`), saving ~560 MB per 10-min unit (~8 GB per series) during active builds.
    - Upgraded `aicn.py clean` to also prune `media/tts_segments`, `.cache/rb_clause`, `media/source_audio.wav`, and `waveform_features_*.npy` while keeping `PPPPPP` gates green (and `source/*` in `--deep`), and updated `merge-series` to remove redundant per-unit MP4/SRT links under `<hub>/deliverables/{16x9,9x16,subtitles}/`.

## 2.5.0 (2026-11-25)
- **Stage 1 Anti-Stall Pass 1, Gap-First Multi-Band Frequency Pass 2B (High / Mid / Low + Reverse Cross-Check & Refine) & Smart Acoustic Gate (`vendor/video-asr-visual-audit/scripts/`, `L-017`)**:
  - **Pass 1 Hardening (`asr-3.0`, `run_asr_and_scan.py`):** Set `condition_on_previous_text=False`, added Simplified Chinese `initial_prompt` for `faster-whisper`, added `--model` CLI flag (hashed into Stage 1 ASR cache key alongside `asr-3.0`), tuned VAD (`threshold=0.20`, `speech_pad_ms=200`), and filtered Pass 1 hallucinations/repetition loops so stale context cannot blank out 30–90s dialogue stretches.
  - **Gap-First Multi-Band Spectral Scanner (`analyze_voice_waveform.py`, `wf-3.0`):** Added `build_multiband_audio_streams()` (`full_vocal` 120–7500 Hz, `high` 900–7500 Hz, `mid` 300–3400 Hz, `low` 85–1400 Hz, `raw_clean` 100–7500 Hz) and `detect_uncovered_multiband_gaps()` which masks already-transcribed Pass 1 spans FIRST, eliminates the `0.024–0.080` RMS dead zone, and splits uncovered regions `> 10s` at energy valleys so Whisper always decodes crisp short windows.
  - **Multi-Band Pass 2B + Reverse Cross-Check & Refine (`run_asr_and_scan.py`):** Added `run_multiband_pass2b_recovery()` and `fuse_and_refine_multiband_candidates()` — probes `full_vocal` first, sweeps active `high` / `mid` / `low` bands whenever uncovered `< 65%` or borderline confidence, runs reverse cross-check on `raw_clean` when Demucs attenuated vocals (child/cartoon/phone voices), fuses candidates by cross-band consensus + text overlap, keeps high-confidence 1-char CJK exclamations, trims spans to active band energy onset/offset, and writes `data/01_pass2b_recovery_report.json`.
  - **Smart Acoustic Gate (`analyze_voice_waveform.py`, `verify_stage_1.py`):** Removed the blind `or not has_sub_clause` exemption; unprobed strong vocal bursts (`peak_voc_rms >= 0.035`) are now flagged alongside `longest_uncovered_vocal_gap_s`, while pure BGM/SFX gaps explicitly confirmed in `verified_non_speech_gaps` remain deadlock-free (`L-015`).
  - **Tests (`tests/test_stage1_multiband_asr.py`):** Added 5 regression tests covering dead-zone Gap-First splitting, High/Mid/Low + reverse recovery, 1-char exclamation & hallucination guards, and Smart Acoustic Gate enforcement.

## 2.4.0 (2026-11-25)
- **VieNeu-TTS v3 Turbo CUDA Single-Process `infer_batch()` (`scripts/aicn_audio.py`, `L-016`)**:
  - Replaced multi-process CPU-style `ProcessPoolExecutor` spawning on CUDA machines with a single in-process PyTorch GPU `Vieneu` instance using `infer_batch(batch_size=16)` (configurable via `tts_batch_size` in `config/audio_mix.json`, or `AICN_TTS_DEVICE=cpu` override), grouped by `(voice, temperature, top_k)` with atomic per-chunk cache writes.
  - Measured on NVIDIA RTX 2060 6 GB: **4.23s for 16 sentences (RTF 0.127, 3.78 sent/s, peak VRAM 498 MB)** — ~3–4× faster than multi-process single-sentence calls while eliminating Windows `DefaultCPUAllocator` RAM OOM spikes. Non-CUDA (macOS Apple Silicon / CPU) machines seamlessly keep the ONNX `fp32` `ProcessPoolExecutor` path.
- **Whisper `large-v3` Default ASR & Stage 1 `v2.0.0+` Acoustic Recovery Fix (`vendor/video-asr-visual-audit/scripts/`, `L-015`, `L-016`)**:
  - Upgraded default Whisper ASR model in `run_asr_and_scan.py` from `small` to `large-v3` (overridable via `AICN_WHISPER_MODEL`), prioritizing `int8_float16` before `float16` on CUDA for comfortable 6 GB VRAM headroom and dramatically fewer Chinese homophone errors.
  - Fixed Stage 1 `analyze_voice_waveform.py` (`v2.0.0+` non-hardsub mode) so unverified `"phone_call"` / `"whisper"` BGM bursts already probed by Pass 2B do not deadlock `verify_stage_1.py`.
  - Fixed Pass 2B in `run_asr_and_scan.py` to emit exact per-sub-segment `[pad_s + sg.start, pad_s + sg.end]` spans and skip sub-segments overlapping Pass 1 segments `>= 35%`.
- **Tests (`tests/test_aicn_audio.py`)**:
  - Added regression test verifying `presynth()` uses single-process CUDA `infer_batch()` batching and atomic WAV caching.

## 2.3.0 (2026-11-24)
- **Thin Dynamic Hongguo Wrapper & Mandatory Upstream Release Preflight (`scripts/hg_tool.cjs`, `scripts/aicn_radar.py`, `SKILL.md`, `L-014`)**:
  - Updated for upstream `jackotom/hongguo-drama v8.2` (merging PR #189 cross-platform SDK v5 helper + `--serve` JSONL reuse, PR #190 up-to-8 batch SDK resolution + `1001`/`1004` content types, and unified official V8/current-app entry first -> SDK fallback).
  - Retired and removed redundant `scripts/hg_sdk_helper.py` (no more duplicated `phone_account` internal imports inside `aicn`).
  - Added `node <skill>/scripts/hg_tool.cjs check-upstream [--sync] [--strict] [--offline] [--json]` to verify the latest GitHub release of `jackotom/hongguo-drama`, auto-sync `tools/hongguo-drama` to the latest release tag, and dynamically introspect live `src/native/*` exports and `scripts/sdk-playback/resolve_cli.py` capabilities.
  - Added `hg_tool.cjs details <series_id...>` (delegating to upstream `public-details.js`) and `hg_tool.cjs album <album_id>` (delegating to upstream `hongguo-creator-album.js`), and updated `resolveRepoDir()` to walk up from `process.cwd()` so running from inside `<project-root>` finds `tools/hongguo-drama` automatically.
  - Removed hardcoded inline `hongguoduanju.com/detail` Node snippet from `scripts/aicn_radar.py` (`enrich_hongguo_details` now delegates to `hg_tool.cjs details --batch --json`, and `sync_hongguo` runs `check-upstream --json` first).
  - Codified the mandatory pre-sourcing `check-upstream` + anti-hardcoding wrapper contract in `SKILL.md`, `references/sourcing_and_analytics.md`, `LESSONS.md`, and regression tests in `tests/test_hg_tool.py`.

## 2.2.0 (2026-11-24)
- **DSP Attack-Hold-Release & RBJ EQ, Stage 1 Acoustic Whisper/Phone Recovery, Stage 2 Overflow Guard & End-to-End Content-Hash Caching**:
  - Upgraded `scripts/aicn_audio.py` with `follow_hold` anti-pumping envelope, RBJ peaking/high-shelf biquads, dynamic `>5 kHz` vocal softening during dub, active-frame `spectral_profile`, and strict user-override preservation.
  - Enhanced Stage 1 `analyze_voice_waveform.py` / `run_asr_and_scan.py` with modulation-gated `whisper`/`phone_call` speech recovery from separated vocals and SHA-256 content-hash caching across Stage 1–3, plus Stage 2 `validate_bilingual_script.py` TTS overflow prediction.
  - Added `aicn.py update-series` (slug/title rename + metadata preservation) and Windows CUDA DLL + mixed-HEVC Stage 6 merge fixes (`v2.1.3`–`v2.1.5`).

## 2.1.2 (2026-11-24)
- **Cross-Platform Hongguo SDK v5 Playback (`scripts/hg_sdk_helper.py`, `scripts/hg_tool.cjs`, `L-013`)**:
  - Added `scripts/hg_sdk_helper.py` using `aicn_platform.file_lock` and `hongguo-drama/scripts/sdk-playback/vendor/phone_account` (`pycryptodome` + `unicorn`), bypassing the upstream `darwin`/`electronApp()`/`fcntl` restrictions so Windows, macOS, and Linux CLIs resolve full 1080p episodes cleanly (~1s/ep in `--serve` mode) even when legacy Hongguo App endpoints return `200 / 0 bytes`.
  - Updated `scripts/hg_tool.cjs` (`SdkSessionClient`, `selectSdkVariant`) to use `hg_sdk_helper.py --serve` first with automatic `fetchAppPlayUrl` fallback.

## 2.1.1 (2026-11-24)
- **Windows Antigravity (AGY) 6/6 Skill Discovery & Standalone Vendor Imports**:
  - Updated `install.ps1` to install **real directory copies** (replacing NTFS Junctions) into `%USERPROFILE%\.gemini\config\skills\` and `%USERPROFILE%\.claude\skills\` so Antigravity on Windows natively discovers all 6/6 skills (`aicn` + all 5 vendored stage skills) for both the main agent and sub-agents.
  - Added `.aicn-managed` sync tracking so re-running `.\install.ps1` after `git pull` refreshes managed copies safely (never overwriting unrelated user folders unless `-Force` is passed), auto-persists `AICN_PY` when VieNeu-TTS is detected, and verifies all 6 AGY real-dir skills on exit.
  - Updated all 10 `vendor/*/scripts/*.py` modules to resolve `aicn_platform.py` from both `../../../scripts` (in-repo) and `../../aicn/scripts` (standalone sibling install under `~/.gemini/config/skills/`).
  - Added regression test in `tests/test_aicn_platform.py` verifying standalone sibling vendor imports.

## 2.1.0 (2026-11-24)
- **Windows 10/11 + NVIDIA CUDA Support & Cross-Platform Architecture (`scripts/aicn_platform.py`)**:
  - Added stdlib-only `scripts/aicn_platform.py` centralizing OS/CPU/RAM/GPU detection (Apple Silicon Metal + NVIDIA CUDA), cross-platform file locking (`fcntl.flock` on POSIX, `msvcrt.locking` + `threading.Lock` on Windows), tool/Python discovery (`AICN_PY`, `~/.local/bin`, `/opt/homebrew/bin`, `imageio_ffmpeg` fallback), POSIX path normalization & concat escaping, video encoder backend selection (`videotoolbox` | `nvenc` | `cpu` with functional 1-frame NVENC check and no `-hwaccel cuda` before CPU overlay), and ASR/Demucs backend dispatch (`mlx` | `faster-cuda` | `faster-cpu`; `mlx` | `torch-cuda` | `torch-cpu`).
  - Updated `scripts/aicn.py`, `scripts/aicn_audio.py`, `scripts/dd_tool.py`, `scripts/dy_tool.py`, `scripts/hg_tool.cjs`, `scripts/aicn_radar.py`, and all `vendor/` scripts (`run_asr_and_scan.py`, `extract_audit_frames.py`, `analyze_voice_waveform.py`, `init_workspace.py`, `cicd_gate.py`, `composite_and_verify.py`, `apply_channel_branding.py`, `render_vertical_9x16.py`, `split_compiled_episodes.py`, `verify_stage_5.py`, `assemble_master_audio.py`) to route hardware/tool/path/lock operations through `aicn_platform.py` while preserving 100% macOS Apple Silicon compatibility.
  - Added `install.ps1` for Windows directory-junction linking into `%USERPROFILE%\.claude\skills` and `%USERPROFILE%\.gemini\config\skills` plus optional `-InstallTools` portable `ffmpeg`/`ffprobe`, `rubberband`, and `node` installation.
  - Synced documentation (`README.md`, `SKILL.md`, `references/*`, `vendor/*/SKILL.md`).

## 2.0.0 (2026-11-24)
- **Dub + Watermark + Translate Only (`v2.0.0`, `L-012`)**:
  - Removed all burned-in subtitle overlay, Style-B pill plate rendering, GaussianBlur hardsub masking, and default 5fps hardsub bbox scanning across `scripts/aicn.py` and `vendor/` (`init_workspace.py`, `run_asr_and_scan.py`, `analyze_voice_waveform.py`, `verify_stage_1.py`, `validate_bilingual_script.py`, `composite_and_verify.py`, `verify_stage_5.py`).
  - `aicn.py render` now cleanly muxes `source/master_source.mp4` + `media/master_audio_48k.wav` + optional dual-corner watermarks (`--brand-dir`, scaled cleanly for portrait/landscape) via hardware `h264_videotoolbox` / `hevc_videotoolbox`, or stream-copies video (`-c:v copy -sn`) when no watermark is set.
  - `aicn.py verify-render` (with backward-compatible alias `verify-overlay`) checks staging MP4 existence, codec/audio compliance (`h264`/`hevc`, `aac 48kHz stereo`, `0` subtitle streams), and `av_sync_and_frame_integrity`.
- **ShortMax Relay HLS Fix (`scripts/dd_tool.py`, `tests/test_hg_tool.py`)**:
  - `play_info(series_id, ep, slug=...)` and `cmd_download` send per-series `Referer: https://dramadunyam.com/en/series/<slug>`.
  - Relative `/...` stream URLs (e.g. `/vr/dr/hls/.../main.m3u8?auth_key=...`) are prefixed with `BASE_URL`.
  - `download_stream` includes `Cookie: <jar cookies>` and per-series `Referer` in `ffmpeg -headers` for HLS relay downloads.
- **Docs & Tests**: Updated `SKILL.md`, `references/*`, `templates/*`, `LESSONS.md`, `tests/test_aicn.py`, and `tests/test_hg_tool.py`.

## 1.6.0 (2026-11-21)
- **Full-Series RSI Audit & ~45m Streaming Pipeline Optimization (`L-011`)**:
  - **Audio/Scene Sync & Frame Integrity (`init_workspace.py`, `aicn.py`)**: Added `r_fps`/`avg_fps` to `init_workspace.py` `specs` with mode-fps + `setpts=PTS-STARTPTS`/`-avoid_negative_ts make_zero` normalization; added `av_sync_and_frame_integrity` hard gate in `aicn.py verify-overlay` and uniform stream-spec + post-concat A/V sync checks in `merge-series`.
  - **Auto `strip_y0` Calibration & `1080×1920` Portrait Fix (`init_workspace.py`, `run_asr_and_scan.py`, `aicn.py`)**: Added `calibrate_strip_y0()` pre-flight keyframe sampling in `init_workspace.py`; fixed portrait detection from `width < 1000` to `height > width` in `run_asr_and_scan.py` and `aicn.py resolve_style_for_profile()`.
  - **Decoupled `series_bible.json` & Hub-Shared TTS Cache (`init_workspace.py`, `aicn_audio.py`)**: Removed `config/series_bible.json` from `stage_0_gate.json` `artifact_paths` so Stage 2 glossary edits never invalidate Stage 0; shared `.cache/tts_sent` at `<hub>/.cache/tts_sent` across all units.
  - **Streaming & Lock-Safe Orchestration (`aicn.py`, `SKILL.md`, `production_time.md`)**: Added `--units` streaming, overlapped Metal/CPU `prep`, and cross-process `fcntl.flock` (`gpu/cpu/media`) in `cmd_run_series`, plus lean 2–3 worker cap contract.
  - **Regression Tests (`tests/test_aicn.py`)**: Added tests for `1080×1920` portrait detection/style, `calibrate_strip_y0` + decoupled `series_bible.json`, and Stage 4 `av_sync_and_frame_integrity` rejection (50/50 tests passing).

## 1.5.1 (2026-11-20)
- **Per-Clause Dub Sync Fix & Stage 3 Sync Gate (`aicn_audio.py`, `verify_stage_3.py`, `L-010`)**:
  - Fixed multi-clause early voice desync (measured up to `-5.334s` in `nam-18-tuoi-toi-che-tao-than-khi` `unit_01` `grp=157`): `group_lines()` now caps groups (`max_group_segs=4`, `max_group_dur=8.0`), and `cmd_dub()` splits each synthesized group WAV into per-clause pieces, time-stretches each piece to its own clause window, and places every piece at `max(s0, prev_sp_e + 0.02)` instead of placing the whole group contiguously.
  - Added `dub_sync` hard check in `aicn_audio.py` `cmd_verify` and `speech_start` drift enforcement (`[-0.15s, +0.75s]` vs `02_bilingual_script.json` `start`) in `verify_stage_3.py` so Stage 3 blocks any early/late audio desync.
  - Added 3 unit/regression tests in `tests/test_aicn_audio.py` (47/47 tests passing).

## 1.5.0 (2026-11-20)
- **DramaDunyam Open API Engine (`scripts/dd_tool.py` + `aicn_radar.py sync-dramadunyam`, `L-009`)**:
  - Added pure-Python stdlib CLI `scripts/dd_tool.py` (`top`, `list`, `search`, `detail`, `download`) using native `/api/config` `dd_bilet` guest session cookies (HTTP 412 auto-refresh, clean fail/skip on HTTP 402 paywalls, zero CAPTCHA/paywall bypassing).
  - Enforces clean English (`lang=en`) and non-adult (`yetiskin != true`) filtering across `tag=ai-short-dramas`, `populer`, and `/api/siralama`.
  - Integrated `sync-dramadunyam` into `scripts/aicn_radar.py` (`--platform dramadunyam` + `sync-all`).
- **9:16 Portrait (`720×1280`) & English Source Compatibility (`run_asr_and_scan.py`, `aicn.py`)**:
  - Generalized `scan_hardsub_and_scenes()` and `find_hardsub_intervals()` in `run_asr_and_scan.py` for narrow/portrait (`width < 1000`, `xc = width // 2`, extended `y_bot`) and added `resolve_source_language()` reading `--source-lang` / `project_config.json` / `series_bible.json` (`--source-lang en|zh|auto`).
  - Added `resolve_style_for_profile()` (`720w` auto-scales `font_size=28`, padding, and `max_line_px` inside `W - 120`) and proportional corner watermark scaling in `aicn.py`, plus `init-series --source-lang` and `merge-series` `deliverables/9x16/` fallback.

## 1.4.2 (2026-11-20)
- **Mixed-Source Concatenation Fix (`init_workspace.py`, `L-008`)**:
  - Expanded episode stream uniformity checks to verify `profile`, stream `index`, `time_base`, `audio.codec_name`, and `audio.profile` (catching Douyin vs Bilibili stream order reversal `0=audio/1=video`, `HE-AACv2` vs `AAC-LC`, and `1/15360` vs `1/16000` timescale mismatches).
  - Normalized mixed episodes with explicit `-map 0:v:0 -map 0:a:0 -video_track_timescale 15360` and added post-concat duration verification against summed source episodes.

## 1.4.1 (2026-11-20)
- **Douyin Native Engine (`Evil0ctal/Douyin_TikTok_Download_API` via `scripts/dy_tool.py`)**:
  - Installed `tools/Douyin_TikTok_Download_API` + lightweight `tools/.venv-dy` (`wreq`, `curl_cffi`, `playwright`).
  - Added `scripts/dy_tool.py` (`detail`, `download`, `mix`, `hot`) using pure-Python `ABogus` + `websign` (`x-secsdk-web-signature`) + Chrome guest `UIFID_TEMP` cookie minting (zero login required) — live verified fetching watermark-free 1080p MP4 from Douyin (`7707844707132476726`, `17.71 MB`).
- **Unified Multi-Platform Analytics & Search Index (`scripts/aicn_radar.py`)**:
  - Indexes **Hongguo** (`rank`, `new`, `first_visible_time`, `likes`, `favorites`), **Douyin** (`detail` + 2-hop `related_posts` AI-drama BFS + `hot`), and **Bilibili** (`bilisearch`) into SQLite + FTS5 (`data/drama_index.db`) with recency-weighted velocity `heat_score`.
- **Chinese-First Sourcing & Facebook Caption RSI (`L-006`, `L-007`)**:
  - Enforced strict **no-YouTube sourcing** rule for Chinese dramas (`SKILL.md`, `references/sourcing_and_analytics.md`): search in Chinese keywords first and acquire only from original Chinese platforms (Hongguo, Douyin, Bilibili, Hema, Kuaishou).
  - Documented 2-line Facebook upload metadata format (`[TRỌN BỘ THUYẾT MINH] ...` + lowercase broad hashtags `#aishortfilmdrama #aishortdrama #aifilm #phimai ...`).

## 1.4.0 (2026-11-20)
- **Primary Hongguo Engine Switch (`jackotom/hongguo-drama` via `scripts/hg_tool.cjs`)**:
  - Retired and deleted `openhongguo` (`ohg v0.4.0`) after live HTTP debugging confirmed ByteDance returns HTTP 200 / 0 bytes on legacy POST playback routes.
  - Added unified Node.js CLI `scripts/hg_tool.cjs` backed by `tools/hongguo-drama` (`rank`, `new`, `search`, `episodes`, `download`, `fetch-covers`), using the working `GET /reading/bookapi/video_tab/multi_video_model/v1/` V5 bodyless signature + local `spade_a` CENC-AES-CTR key derivation + `ffmpeg -decryption_key` decryption.
  - Live verified end-to-end on Ep 1 of 《来自未来的女儿》 (`7696412960813485081`, 1080p HEVC `1920x1080`, 8.65 MB, 141.7s, 9.1s total).
- **Sourcing, Analytics & Candidate Presentation Contract (`references/sourcing_and_analytics.md`)**:
  - Added freshness-first discovery (`hg_tool.cjs new` sorted by launch date descending + `rank` hot charts) so candidate picks never drift to stale/old titles.
  - Codified Mandatory Candidate List Presentation Contract in `SKILL.md`: every shortlist presented to the user must include Vietnamese translated title, Chinese title, Vietnamese `--series-slug`, metadata/recency signal, Vietnamese synopsis, and embedded local `.jpg` cover thumbnails (`hg_tool.cjs fetch-covers`).
- **Recursive Self-Improvement (RSI) Protocol (`references/recursive_self_improvement.md` + `LESSONS.md`)**:
  - Added formal 4-step RSI loop (`Detect & Measure -> Root-Cause Audit -> Codify Guardrail -> Verify & Bump`) and pre-populated `LESSONS.md` (`L-001..L-005`).
  - Added unit test suite `tests/test_hg_tool.py` covering `hg_tool.cjs` CLI, episode spec parsing, and repo resolution.

## 1.3.1 (2026-11-20)
- **Series naming & folder/markdown contract**:
  - `aicn.py init-series` now enforces Vietnamese translated, no-accent, lowercase, hyphen-separated `--series-slug` (`^[a-z0-9]+(-[a-z0-9]+)*$`, e.g. `nam-18-tuoi-toi-che-tao-than-khi`).
  - Expanded `references/folder_contract.md` and `SKILL.md` with the complete parent/child directory tree, per-folder contents, and per-stage Markdown checklist/report templates & fill formats.

## 1.3.0 (2026-11-20)
- **Full-series release contract ("1 published video = 1 FULL series")**:
  - Working batches under `units/*` are strictly internal work slices (caching, QA, pipelining) — never standalone uploads.
  - `aicn.py discover` and `PROGRESS.md` track `FULL RELEASE: READY / PENDING (X/Y batches PASS)`.
  - `aicn.py merge-series --hub H`: verifies all batches passed Stage 5, stream-copies all batch MP4s + time-shifted SRTs into `deliverables/final_<series>_full_vi.mp4` + `final_<series>_full_vi.srt`, logs `[release]` to hub `CHANGELOG.md`, and refreshes `PROGRESS.md`.
  - `aicn.py run-series --hub H --phase prep|produce`: hardware-overlapped full-series runner (`Metal GPU: separate` ∥ `CPU: dub+mix+master+verify` ∥ `Media Engine: render+verify-overlay+qa-extract`), preserving every human/agent visual QA gate.
- **Stage 1 ASR & 5 fps scan (`vendor/video-asr-visual-audit`)**:
  - Disabled unused `word_timestamps` in Whisper Pass 1 (`run_asr_and_scan.py`): **3.33× faster** on warm MLX Metal (`72.03 s → 21.63 s` on 120 s real slice).
  - Fast-math 5 fps hardsub scan (skip frames with zero candidate pixels + `int16` subsampled scene-cut): **38.86 s → 29.73 s** (-23%) on 609.5 s unit 07, **211/211 bit-exact** `hardsub_intervals`.
  - Fixed stems path mismatch (`media/stems/` vs legacy `media/demucs/`) in `run_asr_and_scan.py`, `analyze_voice_waveform.py`, and `verify_stage_1.py`.
  - Parallelized `extract_audit_frames.py` (4 workers).
- **Stage 3 audio (`aicn-audio-1.1`, full CPU VieNeu dubbing)**:
  - **Fast native 48 kHz master** (`master_mode="fast"`, default): `acompressor` + `ebur128` + linear `volume` + `alimiter` cuts `cmd_master` from **115.38 s** (legacy 192 kHz 2-pass `loudnorm`) to **4.11 s** (**28× faster**) at `-14.00 LUFS`, `-0.80 dBFS` true peak.
  - **Cached-Z `complex64` STFT/iSTFT + piped `lufs()` + 100 Hz RMS** in `cmd_mix`: **56.54 s compute (78.8 s total) → 20.49 s compute** (**2.8–3.7× faster**), identical LUFS/floors (`-14.0 LUFS`, `-21.93 dB`, `-9.0 dB`), median SNR `14.90 dB`.
  - **CPU VieNeu `tts_workers=2, tts_threads=4`** (`fp32` ONNX, active for `>= 8` missing jobs): **+23% faster** (`gen_RTF 0.317 → 0.258` on 12 real sentences) + parallel `rubberband` (`ThreadPoolExecutor`).
  - Kept `STEMS_VERSION = "aicn-audio-1.0"` so `v1.2.x` Demucs stems stay cache-valid; `cmd_verify` now writes `03_pacing_and_audio_report.md`; `sub_only` alignment fix included.
- **Stage 4 render & Stage 5 QA (`ff-1.1`, `vendor/video-localization-qa-review`)**:
  - Enabled `-hwaccel videotoolbox` + quality VBR presets (`--codec h264|hevc|h264_high`, `--quality N`):
    - `h264` (default, `-q:v 58`): **-49% smaller** (~1.86 GB / 100 min), **5.75×** real-time (vs 4.21× baseline, SSIM 0.988).
    - `hevc` (`-q:v 60 -tag:v hvc1`): **-63% smaller** (~1.35 GB / 100 min), **6.06×** real-time (SSIM 0.987).
  - Single-pass dual-corner watermark compositing via `--brand-dir` or `config/project_config.json["watermark"]` (5.59–5.75×).
  - Fixed `verify_stage_5.py` to accept both `h264` and `hevc` (previously blocked `hevc`).
  - Replaced duplicate `shutil.copy2` in `composite_and_verify.py` and `verify_stage_5.py` with hardlinks (`os.link`, saving ~6.3 GB/series), and parallelized QA frame extraction (4 workers).
  - `ff_render_key` hashes font, encoder, and watermark; `band_y0` aligns to multiple of 8; `verify-overlay` records actual renderer (`ff-1.1`).
  - `aicn.py clean --unit U [--dry-run] [--deep]`: frees **~1.2 GB/batch** keeping `PPPPPP` gates intact (`~1.8 GB/batch` with `--deep`).
- **Doctor & Tests**: `doctor` detects `h264_videotoolbox + hevc_videotoolbox`; unit tests expanded and verified with 0 warnings.

## 1.2.1 (2026-11-19)
- MLX Whisper: forced Simplified Chinese (it returned 146 Traditional characters on unit 07) and drops segments Whisper marks as silence or repetition loops (no VAD in mlx-whisper). Full Stage 1 on unit 07: 105 s, sub-clause coverage 210/211 as before, punctuation now kept.
- `plan` understands the ffmpeg engine: prints `render=current` or `stale: <parts>`.
- The ffmpeg band is computed from the scan and the plates (`band_y0`) instead of a fixed y = 760, so 720p, vertical sources and high subtitles are masked in the right place.
- `tts_workers` option for VieNeu. Default 1: VieNeu ONNX already uses every core (3 workers measured 9% faster, 4 slower).

## 1.2.0 (2026-11-19)
- `aicn.py doctor`: probes chip, cores, RAM, ffmpeg filters/encoders, MLX, models and tools; writes `config/machine.json` and names the stack to use.
- Stage 4 default engine is now one ffmpeg pass (`ff-1.0`): Python only draws mask and plate PNGs, ffmpeg decodes, masks, overlays, encodes and muxes. Unit 07: 116 s instead of 207–400 s. Every source frame keeps its own timestamp (VFR-safe): 18,277 frames out of 18,277.
- Mask style `mask_mode`: `blur` (default) or `solid` (black box, about 12% faster); `render --mask` overrides.
- Unchanged inputs skip the render entirely. The old per-frame renderer stays as `render --engine python`.
- Stage 1 Whisper runs on MLX (Metal) when `mlx_whisper` is installed: 48 s instead of 194 s for one pass on unit 07. `AICN_ASR=faster` forces the CPU path.

## 1.1.0 (2026-11-19)
- New Stage 3 engine `scripts/aicn_audio.py` replaces `assemble_master_audio.py`, which replaced a missing Demucs stem with silence and shipped dub-only audio.
- Demucs (MLX) stems are mandatory. The original voice, music and effects stay in the master.
- Frequency-aware mix: 12 bands, about 10 ms frames, the original is ducked only where and as much as the dub needs, with floors (voice -18 dB, music -9 dB).
- Dub read per sentence (comma-chained clauses merged): fewer mis-toned short fragments.
- Speed: rubberband R3 with formants preserved (base 1.10×, up to 1.25× to fit). `atempo` removed: it doubled the word error rate.
- Expander removes the TTS hiss floor. Dub chain: high-pass, presence, 3:1 compression.
- Master: 2-pass loudnorm to -14 LUFS, -1 dBTP, 24-bit.
- Audio gate (`data/03_mix_report.json`): loudness, stems match source, dub intelligibility, original never muted, original present, dub fits.
- `references/audio_mix.md`; audio unit tests.

## 1.0.0 (2026-11-19)
- Renamed from `drama-reup-pipeline` to `aicn`; engine `scripts/aicn.py`.
- Stage skills vendored under `vendor/`; `cicd_gate.py` is found there first.
- Renderer styleB-1.4: per-Chinese-interval blur, on-frame width re-measure, mask grown by 1.5 × feather.
- Display windows: hold (overlap ≥ 0.25 s), snap (≤ 1.0 s late, previous cue ≤ +0.3 s), frame-quantized.
- Stage 4 gate checks blank coverage, line count, chunks, duration.
- `discover` marks gates whose media were deleted with `x`.
- Tested end to end on unit_07_ep61_70 (10 episodes, 609.5 s): full render 207–243 s, one-line fix 38 s.
- Unit tests for display windows, chunking, cache keys and the CLI.
