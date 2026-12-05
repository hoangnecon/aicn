# AICN Drama Localization Plugin (`aicn` · v3.4.0) — Workspace Routing & Non-Bypass Rules

Applies whenever working on Chinese (`红果`/`抖音`/`B站`) or English (`DramaDunyam`) short-drama Vietnamese dubbing, or inside any workspace containing `series_bible.json`, `source_inbox/`, `units/`, `02_bilingual_script.json`, or `deliverables/final_*_full_vi.mp4`.

Plugin root (`<aicn>`): directory containing `plugin.json` and `scripts/aicn.py` (or `$AICN_HOME` if set).
Python runtime (`$AICN_PY`): `C:\Work\Tools\VieNeu-TTS\.venv\Scripts\python.exe` on Windows, `/Users/Shared/Tools/VieNeu-TTS/.venv/bin/python` on macOS.

## 1. Intent-Driven Skill Routing (Load Before Acting)
Match the user's explicit `/aicn-*` command or natural-language goal and read its `SKILL.md` first:
- **Find / pitch new dramas (`/aicn-scout`):** `skills/aicn-scout/SKILL.md`
- **Download raw & scaffold Series Hub / batches (`/aicn-create`):** `skills/aicn-create/SKILL.md`
- **Stems + Hybrid OCR/Whisper ASR + CAM++ diarization + visual audit + VI dub script (`/aicn-script`):** `skills/aicn-script/SKILL.md`
- **VieNeu CUDA dub + STFT mix + NVENC watermark + full merge + poster (`/aicn-produce`):** `skills/aicn-produce/SKILL.md`
- **Read-only QA across gates, pacing, LUFS, frames & merge (`/aicn-audit`):** `skills/aicn-audit/SKILL.md`
- **Surgical repair of a reported line, voice, timing, mix, or logo defect (`/aicn-fix`):** `skills/aicn-fix/SKILL.md`
- **Workspace status, time estimate, intermediate cleanup, or raw-preserving reset (`/aicn-clean`):** `skills/aicn-clean/SKILL.md`

## 2. Mandatory Production Contracts
1. **1 Full Series = 1 Published Video:** Deliver `deliverables/final_<series>_full_vi.mp4` + `deliverables/subtitles/final_<series>_full_vi.srt` via `aicn.py merge-series`. Working folders under `units/` are strictly internal batches.
2. **Full `voice_dub` Mandatory:** Vietnamese dubbing + dual-corner channel watermark + external `.srt` (zero burned-in subtitle overlay, zero `sub_only` downgrade).
3. **Pure Content-SHA-256 Cache & Chained Gates:** Never wipe `<project_root>/.cache/content_hash.db` or re-run unaffected units during a fix. Use `aicn.py locate` for surgical fixes and `aicn.py audit` + `read_file` on `roi_calibration.jpg`, `3x4` `audit_contact_sheet.jpg` / `qa_contact_sheet.jpg`, and `speaker_portraits.jpg` for visual QA (zooming into individual `frame_*.jpg` only on anomalies).
4. **Original Sources Only:** Never source Chinese dramas from YouTube; run `node <aicn>/scripts/hg_tool.cjs check-upstream --json` before any Hongguo query.
5. **Single House Voice `"Trúc Ly"` Mandatory:** Use ONLY voice `"Trúc Ly"` across 100% of characters, speakers, and cues in every series (`series_bible.json` `characters[*].voice_id` and `voices[*]` all `"Trúc Ly"`, `audio_mix.json` `"voice": "Trúc Ly"`). Keep distinct `speaker` IDs (`M1`, `F1`, `F2`, `SYSTEM`, etc.) solely for pronoun consistency and turn separation — NEVER assign multiple TTS voices unless the user explicitly asks for multi-voice (`"allow_multi_voice": true` in `series_config.json`).
6. **Structured Stage 2 Translation (`aicn_translate.py`) & Stage 0 Lock:** Always run Stage 2 through `aicn_translate.py` (`outline-input` -> `prep` -> chunked 4-column `chunks/chunk_XX_draft.tsv` -> `apply`/`patch`). NEVER write ad-hoc scratch translation merge scripts or hand-edit `02_bilingual_script.json` timestamps during initial authoring. Stage 0 automatically locks both `target_resolution` and modal `target_fps` in `series_config.json`, while `run-series --phase produce` streams single-warm-VieNeu `[AICN_UNIT_READY]` markers concurrently into NVENC render.
