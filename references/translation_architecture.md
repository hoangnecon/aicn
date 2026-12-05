# Structured 3-Tier Translation Architecture (`v3.4.0` · `aicn_translate.py`)

AICN `v3.4.0` replaces ad-hoc per-unit JSON rewriting with a deterministic, chunked **3-Tier Context Architecture** powered by `scripts/aicn_translate.py`. Cheap, fast models (`gemini-4-hydrogen-low`, `deepseek-flash-low`) receive only the exact slice of context they need (~5–6 KB markdown + ~55-cue TSV chunks), while Python owns all monotonic timestamps, Stage 3 duration budgets, deterministic text hygiene, and `validate_bilingual_script.py` gate verification.

---

## 1. The 3-Tier Context Model

| Tier | Scope & Storage | Purpose & Contents |
| :--- | :--- | :--- |
| **Tier 1 — Series Hub** | `<hub>/config/series_bible.json`<br>`<hub>/config/series_context.json`<br>`<hub>/data/01_series_outline_input.tsv` | Canonical cast (`spk_clusters`/`speaker_clusters`, `speech_style`, `default_self_pronoun`), episode-filtered `pronoun_matrix` (`from_ep`/`to_ep`), `" / "`-split `glossary`, 100% `"Trúc Ly"` voice lock, plus cross-unit `story_arc`, `pronoun_shifts`, per-unit `summary`/`active_cast`, and rolling 5-cue `tail_cues`. |
| **Tier 2 — Unit Packet & Context** | `<unit>/data/02_translation_packet.json`<br>`<unit>/data/02_translator_context.md` | Full structured metadata + ultra-compact (~5–6 KB) self-contained prompt containing ONLY this unit's `summary`, `pronoun_shifts`, `active_cast`, filtered `pronoun_matrix`, unit-matched `glossary_hits`, previous unit's last 5 `tail_cues`, and 5 strict TSV output rules. |
| **Tier 3 — Chunked Worksheets** | `<unit>/data/02_translation_worksheet.tsv`<br>`<unit>/data/chunks/chunk_01.tsv .. chunk_K.tsv` | Default `55` cues/chunk (`9` columns: `id`, `ep_id`, `scene_break`, `avail_s`, `max_syl`, `impossible_slot`, `speaker_hint`, `glossary_hits`, `zh_text`). Chunks `>= 02` carry a `5`-cue `# CONTEXT_OVERLAP (READ-ONLY)` header so chunk boundaries stay coherent without duplicate translation. |

---

## 2. CLI Reference (`scripts/aicn_translate.py`)

### A. Stage 1.5 Story Pass (`outline-input`)
```bash
$AICN_PY <aicn>/scripts/aicn_translate.py outline-input --hub <hub> [--out <path>] [--units u1,u2,...]
```
- Scans Stage-1-ready units (`data/01_asr_raw_segments.json`) under `<hub>/units/*`, resolves `ep_id` from `00_episodes_manifest.json`, and emits `<hub>/data/01_series_outline_input.tsv` (`unit\tep_id\ttime_s\tspk_cluster\tzh_text`) with header comments specifying the target `<hub>/config/series_context.json` schema.
- One compact Story Pass turn reads this digest and writes `<hub>/config/series_context.json` once for the series before chunk translators fan out.

### B. Unit Preparation (`prep`)
```bash
$AICN_PY <aicn>/scripts/aicn_translate.py prep --unit <unit> [--chunk-size 55] [--overlap 5]
```
- Imports `estimate_vieneu_tts_seconds`, `count_tts_syllables`, and `_load_stage3_pacing_cfg` directly from `scripts/validate_bilingual_script.py` (preserving full `audio_mix.json` pacing config).
- Emits `02_translation_packet.json`, `02_translator_context.md`, `02_translation_worksheet.tsv`, and `data/chunks/chunk_01..K.tsv` (cleaning up stale `chunk_XX.tsv` source slices while preserving existing `*_draft.tsv` files).
- Pre-computes clean inline `glossary_hits` using `tts_text` (e.g. `灵儿=Linh Nhi`, stripping parenthetical notes so models never copy explanations into spoken lines).

### C. Deterministic Compilation & Validation (`apply`)
```bash
$AICN_PY <aicn>/scripts/aicn_translate.py apply --unit <unit> [--draft <path>] [--from-chunks] [--no-validate]
```
- Reads `--draft <path>`, OR auto-merges sorted `data/chunks/chunk_*_draft.tsv` into `data/02_translation_draft.tsv` (when `02_translation_draft.tsv` is missing, any chunk draft has a newer `mtime`, or `--from-chunks` is passed), OR reads existing `02_translation_draft.tsv` (preserving `patch` edits across subsequent `apply` calls).
- Tolerates UTF-8 BOM, `\r\n`, `#` comments, optional header rows, markdown fences (```` ``` ````), and 3-column rows (`tts_text = sub_text`).
- Merges onto exact monotonic timestamps from `01_asr_raw_segments.json`, writes `02_glossary_and_pronunciation.md` & `data/02_bilingual_script.json`, and runs `validate_bilingual_script.py --workspace <unit>` + per-cue/group diagnostics:
  - **On PASS `100.0/100`:** deletes stale `data/02_translation_fixlist.json`, atomically updates `<hub>/config/series_context.json` `units[<unit>]["tail_cues"]` (last 5 cues under `ap.file_lock`), and exits `0`.
  - **On FAIL:** writes concise `data/02_translation_fixlist.json` with `failed_checks` and ONLY failing cue IDs (`id`, `raw_ids`, `reasons`, `avail_s`, `current_syl`, `target_max_syl`, `group_raw_ids`/`hint` on multi-clause overflows, `ipa_phonemize_empty` pinpointing, or top-5 `syl_rate` trim candidates on `mean_syl > 5.6`), and exits `2`.

### D. Surgical Repair (`patch`)
```bash
$AICN_PY <aicn>/scripts/aicn_translate.py patch --unit <unit> --fixes <fixes.tsv> [--no-validate]
```
- Loads `02_translation_draft.tsv` (or merges `chunks/*_draft.tsv` / reconstructs from `02_bilingual_script.json`), replaces ONLY the cue IDs present in `--fixes`, writes `02_translation_draft.tsv` atomically, and re-runs `apply`.

---

## 3. Budget Math, Guards & Auto-Hygiene

- **Exact Stage 3 Elastic Window (`avail_s`):**
  - `avail_s = max(0.15, min(next_start - lead_gap_s, end + max_overhang_s) - start)` (`video_dur` bound on last cue).
- **Calibrated `max_syl` & `impossible_slot`:**
  - Probes `k = 1..44` via `estimate_vieneu_tts_seconds()`, honoring `0.52s` (`1`-syl) and `0.68s` (`2`-syl) VieNeu v3 Turbo floors, `cap_short = max_tempo_short - 0.10` (`1.22x` default), `cap_norm = max_tempo - 0.02` (`1.26x` default), `0.08s` soft-pause reserve for `k >= 7`, and `<= 6.6 syl/s` safety cap.
  - `impossible_slot = True` whenever `avail_s < max(0.43, 0.52 / cap_short)` or `max_syl == 0`.
- **`[DROP]` & `[MERGE_PREV]` Guards:**
  - `[DROP]` is permitted **ONLY** when `impossible_slot == True`; dropping any normal cue records `illegal_drop` and exits `2`.
  - `[MERGE_PREV]` is permitted **ONLY** when a previous kept cue exists with compatible speaker, `gap <= 1.2s`, and merged span `<= 6.0s` (extending `prev["end"]`, appending `zh_text` & `raw_ids`); otherwise records `illegal_merge` and exits `2`.
- **Deterministic Auto-Hygiene:**
  - Normalizes `...` / `....` / `……` → `…`, collapses `,,` → `, ` and extra spaces.
  - Maps speaker aliases (`name_vi`, `name_zh`, `SPK_xx`, case-insensitive) → canonical `speaker_id`.
  - Wraps unwrapped `ALPHANUM_MIXED_RE` tokens outside `<en>...</en>` in `tts_text`.
  - Enforces `100%` house voice `"Trúc Ly"` (unless `"allow_multi_voice": true`).

---

## 4. Cheap-Model Workflow & Measured Proof

1. Run `aicn_translate.py prep --unit <unit>`.
2. Assign cheap model(s) (e.g., `gemini-4-hydrogen-low` / `deepseek-flash-low`) to read `data/02_translator_context.md` and translate each `data/chunks/chunk_XX.tsv` into 4-column `data/chunks/chunk_XX_draft.tsv` (never writing ad-hoc merge scripts or editing `02_bilingual_script.json`).
3. Run `aicn_translate.py apply --unit <unit> --from-chunks`.
4. If exit code `2`, pass ONLY `data/02_translation_fixlist.json` back to produce a tiny `data/fixes.tsv` and run `aicn_translate.py patch --unit <unit> --fixes data/fixes.tsv`.

**Measured Live Proof (`gemini-4-hydrogen-low` on *Nhu Nhu* Tập 2 `unit_01_ep081_090`):**
- `162` raw cues (`1` `impossible_slot` `#93` cleanly dropped, `161` kept) across `3` chunks (`ctx_bytes = 6,114` bytes).
- Pass 1 flagged `5` cues in `02_translation_fixlist.json`; after `patch` rounds (~`54s` total end-to-end), `validate_bilingual_script.py` scored **`100.0/100 PASS`** (`161/161` IPA compiled, `0` CJK/alphanum leaks, `0` pacing/budget errors, `mean_syl = 3.75 syl/s`, `100.0%` acoustic coverage) and updated `series_context.json` `tail_cues`.
