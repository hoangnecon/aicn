---
name: aicn-script
description: Use when separating audio stems, running Whisper ASR transcription, auditing source keyframes for homophones/names, locking character pronouns and single house voice Trúc Ly in series_bible.json, or translating and editing Vietnamese dubbing scripts ("tách thoại", "chạy ASR", "viết kịch bản", "dịch lời thoại", "chốt xưng hô").
---

# Transcribing & Adapting Dual-Layer Vietnamese Dub Scripts (`/aicn-script`)

## Overview
Drive **Stage 1** (concurrent Demucs stems + Hardsub OCR-first `ocr-1.0` -> `--mode auto` hybrid + lazy Micro-Whisper gap fallback / `BatchedInferencePipeline` fallback + CAM++ `diar-1.0` speaker clustering + `wf-4.2` acoustic snap + `3x4` contact sheet audit) and **Stage 2** (`series_bible.json` character/voice lock + dual-layer `02_bilingual_script.json` with `sub_text` and `<en>...</en>` `tts_text` passing `100/100` calibrated pacing validation).

- `<aicn>`: `$AICN_HOME` if set, else `~/.gemini/config/plugins/aicn` (`../..` from this skill).
- `$AICN_PY`: `C:\Work\Tools\VieNeu-TTS\.venv\Scripts\python.exe` (Windows) or `/Users/Shared/Tools/VieNeu-TTS/.venv/bin/python` (macOS).
- Deep references: `<aicn>/references/visual_audit_handbook.md`, `<aicn>/references/syntax_and_register_guide.md`, `<aicn>/references/zh_vi_ai_tech_glossary.md`, `<aicn>/references/genre_playbooks.md`.

## Mandatory Recipe

### Part A — Stage 1: Concurrent Stems + OCR-First Hybrid ASR, CAM++ Diarization & Visual Audit
1. **Run warm batch prep across pending units (`Demucs (GPU) || OCR (CPU+NVDEC)` -> `--mode auto` OCR-first + lazy Micro-Whisper gap fallback or `BatchedInferencePipeline` when no hardsubs + CAM++ `speaker_cluster` + `series_speaker_bank.json` + `speaker_portraits.jpg` + `3x4` `audit_contact_sheet.jpg`):**
   ```bash
   $AICN_PY <aicn>/scripts/aicn.py run-series --hub <hub> --phase prep
   ```
   *(Pass `--units <u1>,<u2>` to stream selected batches immediately, or `--asr-mode whisper` to force Batched Whisper-first mode when needed.)*

2. **Visually inspect `audit_contact_sheet.jpg` & `speaker_portraits.jpg` via `read_file` and sign Gate 1:**
   Open `<unit>/frames/audit/audit_contact_sheet.jpg` (1 `read_file` call covers all 12 `3x4` labeled keyframes; open individual `frame_NNNNs.jpg` only on anomalies) AND `<unit>/frames/audit/speaker_portraits.jpg` to verify `SPK_xx` character identity, CJK homophones, names, titles, and signs. Record per-frame notes in `<unit>/01_visual_audit_notes.md`, then verify `100/100`:
   ```bash
   $AICN_PY <aicn>/scripts/verify_stage_1.py --workspace <unit>
   ```

### Part B — Stage 2: Living `series_bible.json` & Dual-Layer `02_bilingual_script.json`
1. **Lock character pronouns, register & mandatory single house voice `"Trúc Ly"` in `<hub>/config/series_bible.json`** (and sync `<unit>/config/series_bible.json`):
   Set `"voice_id": "Trúc Ly"` on **100% of characters** and map **every** key in `"voices"` (`"default": "Trúc Ly"`, `"M1": "Trúc Ly"`, `"F1": "Trúc Ly"`, `"SYSTEM": "Trúc Ly"`, etc.) to `"Trúc Ly"`. Keep distinct `speaker` IDs per character (`M1`, `F1`, `F2`, `SYSTEM`, etc.) for turn boundaries and exact directional pronouns (`anh/em`, `trẫm/ái khanh`, `sư phụ/đồ nhi`, `mày/tao` when furious) — NEVER assign multiple TTS voices unless the user explicitly asks for multi-voice (`"allow_multi_voice": true` in `series_config.json`).

2. **Author `<unit>/data/02_bilingual_script.json` from `01_asr_clean.json`:**
   Preserve exact monotonic `start`/`end` slots (`0 <= start[i] < end[i] <= start[i+1] - 0.02`, `dur >= 0.15s`) and populate for every cue:
   - `speaker`: canonical character key matching `series_bible.json`
   - `zh_text`: verified source transcript
   - `sub_text`: clean viewer `.srt` Vietnamese (`<= 84` chars, natural spoken phrasing, zero `<en>` tags)
   - `tts_text`: `VieNeu-TTS` performance line — wrap ALL Latin acronyms/English words in `<en>...</en>` (`<en>AI</en>`, `<en>CEO</en>`, `<en>VIP</en>`), expand numbers/units into spoken Vietnamese (`3000 năm` -> `ba nghìn năm`), split mixed alphanumerics (`F1` -> `<en>F</en> một`), and keep syllable density concise (`mean <= 5.6`, `max <= 6.8 syl/s` over elastic window) so Stage 3 never exceeds `max_tempo`.

3. **Validate & sign Gate 2 (`100/100` required):**
   `<aicn>/scripts/validate_bilingual_script.py` enforces the tightened VieNeu v3 Turbo `1–2`-syllable duration floor (`0.52s`/`0.68s`) and short-tempo headroom (`max_tempo_short - 0.10`) so tight short-line overflows are caught before Stage 3:
   ```bash
   $AICN_PY <aicn>/scripts/validate_bilingual_script.py --workspace <unit>
   ```

## Common Mistakes
- **Assigning multiple TTS voices (`Hải Đăng`, `Ngọc Huyền`, `Thanh Bình`, etc.) instead of `"Trúc Ly"`:** Strictly forbidden by channel house rules. Use ONLY `"Trúc Ly"` across 100% of characters and cues unless the user explicitly requests multi-voice.
- **Editing `sub_text` while leaving `tts_text` bloated:** Stage 3 synthesizes `tts_text`. Trim filler particles in `tts_text` whenever `validate_bilingual_script.py` flags duration budget overflow.
- **Leaving raw English/acronyms unwrapped in `tts_text`:** Causes Vietnamese letter-by-letter mispronunciation; always wrap in `<en>...</en>`.

**Next step:** Stream Stage 2-verified units immediately into `aicn-produce`.
