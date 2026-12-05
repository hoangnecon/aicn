---
name: aicn-script
description: Use when separating audio stems, running Whisper ASR transcription, auditing source keyframes for homophones/names, locking character pronouns and single house voice Trúc Ly in series_bible.json, or translating and editing Vietnamese dubbing scripts ("tách thoại", "chạy ASR", "viết kịch bản", "dịch lời thoại", "chốt xưng hô").
---

# Transcribing & Adapting Dual-Layer Vietnamese Dub Scripts (`/aicn-script`)

## Overview
Drive **Stage 1** (concurrent Demucs stems + Hardsub OCR-first `ocr-1.1` with static disclaimer auto-exclusion, hub `subtitle_roi.json` persistence, `--roi y0,h` override & `roi_calibration.jpg` -> `--mode auto` hybrid + lazy Micro-Whisper gap fallback / `BatchedInferencePipeline` fallback + CAM++ `diar-1.0` speaker clustering + `wf-4.2` acoustic snap + `3x4` contact sheet audit), **Stage 1.5** (`aicn_translate.py outline-input` -> `series_context.json`), and **Stage 2** (3-tier structured translation via `aicn_translate.py prep` -> chunked 4-column TSVs -> `apply` / `patch` validating `100/100`).

- `<aicn>`: `$AICN_HOME` if set, else `~/.gemini/config/plugins/aicn` (`../..` from this skill).
- `$AICN_PY`: `C:\Work\Tools\VieNeu-TTS\.venv\Scripts\python.exe` (Windows) or `/Users/Shared/Tools/VieNeu-TTS/.venv/bin/python` (macOS).
- Deep references: `<aicn>/references/translation_architecture.md`, `<aicn>/references/visual_audit_handbook.md`, `<aicn>/references/syntax_and_register_guide.md`, `<aicn>/references/zh_vi_ai_tech_glossary.md`, `<aicn>/references/genre_playbooks.md`.

## Mandatory Recipe

### Part A — Stage 1: Concurrent Stems + OCR-First Hybrid ASR (`ocr-1.1`), CAM++ Diarization & Visual Audit
1. **Run warm batch prep across pending units (`Demucs (GPU) || OCR v1.1 (CPU+NVDEC)` -> `--mode auto` OCR-first + lazy Micro-Whisper gap fallback or `BatchedInferencePipeline` when no hardsubs + CAM++ `speaker_cluster` + `series_speaker_bank.json` + `speaker_portraits.jpg` + `roi_calibration.jpg` + `3x4` `audit_contact_sheet.jpg`):**
   Unit 1 calibrates dialogue ROI across the bottom 45% (`y_scan0 = int(h * 0.55)`), auto-excludes static disclaimers/watermarks, and persists `<hub>/config/subtitle_roi.json` so Units `02..N` reuse the locked ROI in `0.0s`:
   ```bash
   $AICN_PY <aicn>/scripts/aicn.py run-series --hub <hub> --phase prep
   ```
   *(Pass `--units <u1>,<u2>` to stream selected batches, `--roi y0,h` e.g. `--roi 1251,120` to override hardsub ROI manually, or `--asr-mode whisper` to force Batched Whisper-first mode.)*

2. **Visually inspect `roi_calibration.jpg`, `audit_contact_sheet.jpg` & `speaker_portraits.jpg` via `read_file` and sign Gate 1:**
   Open `<unit>/frames/audit/roi_calibration.jpg` (verify GREEN box frames dialogue cleanly and RED boxes exclude static disclaimers), `<unit>/frames/audit/audit_contact_sheet.jpg` (1 `read_file` call covers all 12 `3x4` labeled keyframes; open individual `frame_NNNNs.jpg` only on anomalies), AND `<unit>/frames/audit/speaker_portraits.jpg` to verify `SPK_xx` character identity, CJK homophones, names, titles, and signs. Record per-frame notes in `<unit>/01_visual_audit_notes.md`, then verify `100/100`:
   ```bash
   $AICN_PY <aicn>/scripts/verify_stage_1.py --workspace <unit>
   ```

### Part B — Stage 1.5 & Stage 2: Living `series_bible.json` + Structured 3-Tier `aicn_translate.py`
1. **Lock character pronouns, register & mandatory single house voice `"Trúc Ly"` in `<hub>/config/series_bible.json`** (and sync `<unit>/config/series_bible.json`):
   Set `"voice_id": "Trúc Ly"` on **100% of characters** and map **every** key in `"voices"` (`"default": "Trúc Ly"`, `"M1": "Trúc Ly"`, `"F1": "Trúc Ly"`, `"SYSTEM": "Trúc Ly"`, etc.) to `"Trúc Ly"`. Keep distinct `speaker` IDs per character (`M1`, `F1`, `F2`, `SYSTEM`, etc.) for turn boundaries and exact directional pronouns (`anh/em`, `trẫm/ái khanh`, `sư phụ/đồ nhi`, `mày/tao` when furious) — NEVER assign multiple TTS voices unless the user explicitly asks for multi-voice (`"allow_multi_voice": true` in `series_config.json`).

2. **Run Stage 1.5 Story Pass (`outline-input` -> `<hub>/config/series_context.json`, once per series/batch):**
   ```bash
   $AICN_PY <aicn>/scripts/aicn_translate.py outline-input --hub <hub>
   ```
   Review `<hub>/data/01_series_outline_input.tsv` in one pass to author `<hub>/config/series_context.json` (`story_arc`, `pronoun_shifts`, `new_characters`, per-unit `summary` & `active_cast`).

3. **Run structured 3-tier unit translation (`prep` -> chunk TSVs -> `apply` -> `patch`, see `<aicn>/references/translation_architecture.md`):**
   NEVER write ad-hoc scratch JSON merge scripts or hand-edit `02_bilingual_script.json` timestamps:
   ```bash
   $AICN_PY <aicn>/scripts/aicn_translate.py prep --unit <unit>
   ```
   - Read `<unit>/data/02_translator_context.md` (~5–6 KB) and translate each `<unit>/data/chunks/chunk_XX.tsv` into 4-column `<unit>/data/chunks/chunk_XX_draft.tsv` (`id\tspeaker\tsub_text\ttts_text`), obeying `max_syl` (`<= max_syl`), wrapping mixed alphanumeric/English tokens in `<en>...</en>` in `tts_text` (clean `sub_text`), ending every `tts_text` with `.`/`!`/`?`/`…`, using `[DROP]` ONLY on `impossible_slot=YES`, and `[MERGE_PREV]` ONLY on tight same-speaker fragments (`gap <= 1.2s`).
   - Compile, run deterministic auto-hygiene, write `02_glossary_and_pronunciation.md`, and run `validate_bilingual_script.py` (`100/100` updates `<hub>/config/series_context.json` `tail_cues`):
     ```bash
     $AICN_PY <aicn>/scripts/aicn_translate.py apply --unit <unit> --from-chunks
     ```
   - If `apply` exits `2`, read ONLY `<unit>/data/02_translation_fixlist.json`, write ONLY the fixed `id`s into `<unit>/data/fixes.tsv`, and run:
     ```bash
     $AICN_PY <aicn>/scripts/aicn_translate.py patch --unit <unit> --fixes <unit>/data/fixes.tsv
     ```

## Common Mistakes
- **Writing ad-hoc scratch scripts to build `02_bilingual_script.json`:** Always use `aicn_translate.py prep` -> `chunks/*.tsv` -> `apply` / `patch`.
- **Assigning multiple TTS voices (`Hải Đăng`, `Ngọc Huyền`, `Thanh Bình`, etc.) instead of `"Trúc Ly"`:** Strictly forbidden by channel house rules. Use ONLY `"Trúc Ly"` across 100% of characters and cues unless the user explicitly requests multi-voice.
- **Editing `sub_text` while leaving `tts_text` bloated:** Stage 3 synthesizes `tts_text`. Trim filler particles in `tts_text` whenever `02_translation_fixlist.json` / `validate_bilingual_script.py` flags duration budget overflow.
- **Leaving raw English/acronyms unwrapped in `tts_text`:** Causes Vietnamese letter-by-letter mispronunciation; always wrap in `<en>...</en>`.

**Next step:** Stream Stage 2-verified units immediately into `aicn-produce`.
