#!/usr/bin/env python3
"""
aicn_translate.py - Structured 3-Tier Translation Architecture for AICN (v3.4.0).

Subcommands:
  outline-input  Build compact multi-unit Chinese OCR digest TSV for Stage 1.5 Story Pass.
  prep           Build 02_translation_packet.json, ultra-compact 02_translator_context.md,
                 and chunked 9-column worksheets (with exact Stage 3 avail_s/max_syl/impossible_slot).
  apply          Merge 4-column draft TSV(s) onto monotonic timestamps, run deterministic auto-hygiene,
                 write 02_bilingual_script.json + 02_glossary_and_pronunciation.md, run Stage 2 validator,
                 and emit either hub series_context.json tail_cues (on 100/100 PASS) or concise 02_translation_fixlist.json.
  patch          Surgically patch fixed cue IDs into 02_translation_draft.tsv and re-run apply.
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

try:
    import aicn_platform as ap
except ImportError:  # pragma: no cover
    ap = None  # type: ignore[assignment]

import validate_bilingual_script as vbs  # noqa: E402


DEFAULT_CHUNK_SIZE = 55
DEFAULT_OVERLAP = 5
DEFAULT_VOICE = "Trúc Ly"


# ----------------------------------------------------------------- IO & Hub helpers
def _load_json(path: str | Path, default: Any = None) -> Any:
    p = Path(path)
    if not p.is_file():
        return default
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default


def _atomic_write_json(path: str | Path, obj: Any) -> None:
    if ap is not None and hasattr(ap, "atomic_write_json"):
        ap.atomic_write_json(path, obj)
        return
    target = os.path.abspath(str(path))
    os.makedirs(os.path.dirname(target), exist_ok=True)
    tmp = f"{target}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            with contextlib.suppress(OSError):
                os.remove(tmp)


def _atomic_write_text(path: str | Path, text: str) -> None:
    target = os.path.abspath(str(path))
    os.makedirs(os.path.dirname(target), exist_ok=True)
    tmp = f"{target}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            with contextlib.suppress(OSError):
                os.remove(tmp)


def resolve_hub_for_unit(ws: str | Path) -> Path | None:
    """Relocation-safe Series Hub lookup for a unit workspace."""
    ws_p = Path(os.path.abspath(str(ws)))
    cfg = _load_json(ws_p / "config" / "project_config.json", {}) or {}
    rel = str(cfg.get("series_hub_rel") or "").strip()
    if rel:
        cand = Path(os.path.abspath(str(ws_p / rel)))
        if cand.is_dir() and ((cand / "units").is_dir() or (cand / "config").is_dir()):
            return cand
    abs_h = str(cfg.get("series_hub_dir") or "").strip()
    if abs_h:
        cand = Path(os.path.abspath(abs_h))
        if cand.is_dir() and ((cand / "units").is_dir() or (cand / "config").is_dir()):
            return cand
    if ws_p.parent.name == "units" and ws_p.parent.parent.is_dir():
        return ws_p.parent.parent
    return None


def _load_bible(ws: Path, hub: Path | None) -> dict[str, Any]:
    if hub is not None:
        hb = _load_json(hub / "config" / "series_bible.json")
        if isinstance(hb, dict):
            return hb
    ub = _load_json(ws / "config" / "series_bible.json")
    return ub if isinstance(ub, dict) else {}


def _load_series_config(hub: Path | None) -> dict[str, Any]:
    if hub is None:
        return {}
    sc = _load_json(hub / "config" / "series_config.json")
    return sc if isinstance(sc, dict) else {}


def _load_series_context(hub: Path | None) -> dict[str, Any]:
    if hub is None:
        return {}
    ctx = _load_json(hub / "config" / "series_context.json")
    return ctx if isinstance(ctx, dict) else {}


def _tsv_cell(val: Any) -> str:
    return re.sub(r"[\t\r\n]+", " ", str(val or "")).strip()


# ----------------------------------------------------------------- Episode & Bible helpers
def _parse_ep_num(val: Any) -> int | None:
    if val is None or val == "":
        return None
    if isinstance(val, (int, float)):
        return int(val)
    m = re.search(r"(\d+)", str(val))
    return int(m.group(1)) if m else None


def _parse_unit_ep_bounds(unit_slug: str, manifest: dict[str, Any] | None) -> tuple[int, int] | None:
    m = re.search(r"ep(\d+)[_-](\d+)", unit_slug, re.IGNORECASE)
    if m:
        lo, hi = int(m.group(1)), int(m.group(2))
        return (min(lo, hi), max(lo, hi))
    eps = (manifest or {}).get("episodes") or []
    nums = [_parse_ep_num(ep.get("ep_index") or ep.get("ep_id")) for ep in eps]
    nums = [n for n in nums if n is not None]
    if nums:
        return (min(nums), max(nums))
    return None


def _resolve_ep_id_for_ts(ts: float, episodes: list[dict[str, Any]]) -> str:
    if not episodes:
        return "ep01"
    for ep in episodes:
        st = float(ep.get("timeline_start_s", 0.0))
        et = float(ep.get("timeline_end_s", 0.0))
        if st - 1e-6 <= ts < et - 1e-6:
            return str(ep.get("ep_id") or f"ep{int(ep.get('ep_index', 1)):02d}")
    last = episodes[-1]
    if ts >= float(last.get("timeline_start_s", 0.0)) - 1e-6:
        return str(last.get("ep_id") or f"ep{int(last.get('ep_index', len(episodes))):02d}")
    first = episodes[0]
    return str(first.get("ep_id") or "ep01")


def _all_characters(bible: dict[str, Any], series_ctx: dict[str, Any]) -> list[dict[str, Any]]:
    chars: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for src in (bible.get("characters") or [], series_ctx.get("new_characters") or []):
        if not isinstance(src, list):
            continue
        for ch in src:
            if not isinstance(ch, dict):
                continue
            sid = str(ch.get("speaker_id") or "").strip()
            if not sid or sid in seen_ids:
                continue
            seen_ids.add(sid)
            chars.append(ch)
    return chars


def _char_clusters(ch: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for key in ("spk_clusters", "speaker_clusters"):
        vals = ch.get(key)
        if isinstance(vals, list):
            for v in vals:
                vs = str(v).strip()
                if vs and vs not in out:
                    out.append(vs)
    return out


def _normalize_glossary(bible: dict[str, Any]) -> list[dict[str, str]]:
    """Normalize glossary (list-of-dicts with ' / ' alias splitting OR legacy dict)."""
    raw = bible.get("glossary")
    entries: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            zh_raw = str(item.get("zh") or "").strip()
            vi = str(item.get("vi") or "").strip()
            tts = str(item.get("tts_text") or vi).strip()
            cat = str(item.get("category") or "").strip()
            if not zh_raw or not vi:
                continue
            for alias in [a.strip() for a in zh_raw.split("/") if a.strip()]:
                if (alias, vi) not in seen:
                    seen.add((alias, vi))
                    entries.append({"zh": alias, "vi": vi, "tts_text": tts, "category": cat})
    elif isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, dict):
                vi = str(v.get("vi") or "").strip()
                tts = str(v.get("tts_text") or vi).strip()
                cat = str(v.get("category") or "").strip()
            else:
                vi = str(v or "").strip()
                tts = vi
                cat = ""
            if not str(k).strip() or not vi:
                continue
            for alias in [a.strip() for a in str(k).split("/") if a.strip()]:
                if (alias, vi) not in seen:
                    seen.add((alias, vi))
                    entries.append({"zh": alias, "vi": vi, "tts_text": tts, "category": cat})
    entries.sort(key=lambda e: len(e["zh"]), reverse=True)
    return entries


def _match_glossary_hits(zh_text: str, glossary_entries: list[dict[str, str]]) -> list[dict[str, str]]:
    hits: list[dict[str, str]] = []
    seen_vi: set[str] = set()
    for ent in glossary_entries:
        if ent["zh"] in zh_text and ent["vi"] not in seen_vi:
            seen_vi.add(ent["vi"])
            hits.append(ent)
    return hits


def _filter_pronoun_matrix(
    bible: dict[str, Any],
    unit_bounds: tuple[int, int] | None,
    active_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = []
    for row in bible.get("pronoun_matrix") or []:
        if not isinstance(row, dict):
            continue
        ep_lo = _parse_ep_num(row.get("from_ep"))
        ep_hi = _parse_ep_num(row.get("to_ep"))
        if unit_bounds is not None and (ep_lo is not None or ep_hi is not None):
            u_lo, u_hi = unit_bounds
            r_lo = ep_lo if ep_lo is not None else 0
            r_hi = ep_hi if ep_hi is not None else 999999
            if r_hi < u_lo or r_lo > u_hi:
                continue
        if active_ids:
            f_spk = str(row.get("from_speaker") or "").strip()
            t_spk = str(row.get("to_speaker") or "").strip()
            if f_spk not in active_ids and t_spk not in active_ids:
                continue
        rules.append(row)
    return rules


def _build_speaker_alias_map(
    chars: list[dict[str, Any]],
    active_cast_ids: list[str] | None = None,
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Return (alias_lower -> canonical speaker_id, spk_cluster -> ordered candidate speaker_ids)."""
    alias_map: dict[str, str] = {}
    cluster_map: dict[str, list[str]] = {}
    active_set = list(active_cast_ids or [])

    for ch in chars:
        sid = str(ch.get("speaker_id") or "").strip()
        if not sid:
            continue
        alias_map[sid.lower()] = sid

        name_vi = str(ch.get("name_vi") or "").strip()
        if name_vi:
            alias_map.setdefault(name_vi.lower(), sid)
            base_vi = re.sub(r"\(.*?\)", "", name_vi).strip()
            if base_vi:
                alias_map.setdefault(base_vi.lower(), sid)
            for part in re.split(r"[/()（）]", name_vi):
                p_clean = part.strip()
                if len(p_clean) >= 2:
                    alias_map.setdefault(p_clean.lower(), sid)

        name_zh = str(ch.get("name_zh") or "").strip()
        if name_zh:
            alias_map.setdefault(name_zh.lower(), sid)
            for part in re.split(r"[/()（）]", name_zh):
                p_clean = part.strip()
                if len(p_clean) >= 2:
                    alias_map.setdefault(p_clean.lower(), sid)

        for cl in _char_clusters(ch):
            cands = cluster_map.setdefault(cl, [])
            if sid not in cands:
                cands.append(sid)

    if active_set:
        for cl, cands in cluster_map.items():
            cands.sort(key=lambda s: (0 if s in active_set else 1, active_set.index(s) if s in active_set else 999))

    for cl, cands in cluster_map.items():
        if cands:
            alias_map.setdefault(cl.lower(), cands[0])

    return alias_map, cluster_map


# ----------------------------------------------------------------- Pacing & Budget helpers
def compute_cue_budget(
    avail_s: float,
    cap_short: float,
    cap_norm: float,
) -> tuple[int, bool]:
    """Compute exact max_syl (via estimate_vieneu_tts_seconds) and impossible_slot."""
    impossible_floor = max(0.43, 0.52 / max(1.01, cap_short))
    if avail_s < impossible_floor:
        return 0, True

    max_syl = 0
    for k in range(1, 45):
        if k == 1:
            probe = "từ."
        elif k < 7:
            probe = " ".join(["từ"] * k) + "."
        else:
            probe = " ".join(["từ"] * (k - 1)) + ", từ."
        est_s = vbs.estimate_vieneu_tts_seconds(probe)
        cap = cap_short if k <= 2 else cap_norm
        if (est_s / avail_s) <= cap and (k / avail_s) <= 6.6:
            max_syl = k
        elif k >= 3:
            break

    return max_syl, (max_syl == 0)


# ----------------------------------------------------------------- Subcommand 1: outline-input
def cmd_outline_input(hub_dir: str | Path, out_path: str | Path | None = None, units_filter: str | None = None) -> Path:
    hub = Path(os.path.abspath(str(hub_dir)))
    if not (hub / "units").is_dir():
        raise FileNotFoundError(f"Invalid Series Hub (missing units/): {hub}")

    unit_dirs = sorted(
        p for p in (hub / "units").iterdir()
        if p.is_dir() and (p / "data" / "01_asr_raw_segments.json").is_file()
    )
    if units_filter:
        want = {x.strip() for x in units_filter.split(",") if x.strip()}
        unit_dirs = [u for u in unit_dirs if u.name in want]
    if not unit_dirs:
        raise FileNotFoundError(f"No Stage-1-ready units (01_asr_raw_segments.json) under {hub / 'units'}")

    bible = _load_json(hub / "config" / "series_bible.json", {}) or {}
    scfg = _load_series_config(hub)
    title = str(scfg.get("title_vi") or bible.get("title_vi") or scfg.get("title_zh") or bible.get("title_zh") or hub.name)

    char_summaries = []
    for ch in bible.get("characters") or []:
        if isinstance(ch, dict) and ch.get("speaker_id"):
            char_summaries.append(f"{ch['speaker_id']}({ch.get('name_vi') or ch.get('name_zh') or ''})")

    lines = [
        f"# series: {title}",
        f"# units: {', '.join(u.name for u in unit_dirs)}",
        f"# bible_characters: {', '.join(char_summaries) or '(none)'}",
        '# target_schema: <hub>/config/series_context.json -> {"story_arc": "...", "pronoun_shifts": [{"unit": "...", "ep": "...", "time_s": 0.0, "from_speaker": "...", "to_speaker": "...", "rule": "..."}], "new_characters": [...], "units": {"<unit_slug>": {"summary": "...", "active_cast": [...], "tone_notes": "...", "tail_cues": [...]}}}',
        "unit\tep_id\ttime_s\tspk_cluster\tzh_text",
    ]

    total_rows = 0
    for u in unit_dirs:
        raw_segs = _load_json(u / "data" / "01_asr_raw_segments.json", []) or []
        ep_man = _load_json(u / "data" / "00_episodes_manifest.json", {}) or {}
        eps = ep_man.get("episodes") or []
        for seg in raw_segs:
            st = float(seg.get("start", 0.0))
            ep_id = str(seg.get("ep_id") or _resolve_ep_id_for_ts(st, eps))
            spk_cl = str(seg.get("speaker_cluster") or seg.get("speaker") or "UNK")
            zh = _tsv_cell(seg.get("text", ""))
            lines.append(f"{u.name}\t{ep_id}\t{st:.2f}\t{spk_cl}\t{zh}")
            total_rows += 1

    target = Path(os.path.abspath(str(out_path))) if out_path else (hub / "data" / "01_series_outline_input.tsv")
    _atomic_write_text(target, "\n".join(lines) + "\n")
    print(f"[outline-input] wrote {total_rows} cue(s) from {len(unit_dirs)} unit(s) -> {target}", flush=True)
    return target


# ----------------------------------------------------------------- Subcommand 2: prep
def _build_cue_packets(
    ws: Path,
    hub: Path | None,
) -> dict[str, Any]:
    raw_path = ws / "data" / "01_asr_raw_segments.json"
    raw_segs = _load_json(raw_path)
    if not isinstance(raw_segs, list) or not raw_segs:
        raise FileNotFoundError(f"Missing or empty {raw_path}")

    manifest = _load_json(ws / "data" / "00_episodes_manifest.json", {}) or {}
    eps = manifest.get("episodes") or []
    prof = _load_json(ws / "data" / "00_video_profile.json", {}) or {}
    video_dur = float(prof.get("duration", 0.0))

    bible = _load_bible(ws, hub)
    scfg = _load_series_config(hub)
    series_ctx = _load_series_context(hub)
    pacing_cfg, _spk_map = vbs._load_stage3_pacing_cfg(str(ws))

    unit_slug = ws.name
    unit_bounds = _parse_unit_ep_bounds(unit_slug, manifest)
    units_ctx = series_ctx.get("units") or {}
    unit_ctx = units_ctx.get(unit_slug) or {}
    active_cast_ctx = [str(x).strip() for x in (unit_ctx.get("active_cast") or []) if str(x).strip()]

    chars = _all_characters(bible, series_ctx)
    _alias_map, cluster_map = _build_speaker_alias_map(chars, active_cast_ids=active_cast_ctx)
    glossary_entries = _normalize_glossary(bible)

    allow_multi_voice = bool(bible.get("allow_multi_voice") or scfg.get("allow_multi_voice"))
    house_voice = str(scfg.get("voice") or pacing_cfg.get("voice") or DEFAULT_VOICE)

    lead_gap = float(pacing_cfg.get("lead_gap_s", 0.05))
    max_overhang = float(pacing_cfg.get("max_overhang_s", 1.20))
    cap_norm = max(1.05, float(pacing_cfg.get("max_tempo", 1.28)) - 0.02)
    cap_short = max(1.05, float(pacing_cfg.get("max_tempo_short", 1.32)) - 0.10)

    cues: list[dict[str, Any]] = []
    seen_speakers: list[str] = []
    unit_glossary_hits: list[dict[str, str]] = []
    seen_gloss_keys: set[tuple[str, str]] = set()

    prev_end = -1.0
    prev_ep = None
    for idx, seg in enumerate(raw_segs):
        cid = int(seg.get("id", idx + 1))
        st = float(seg["start"])
        et = float(seg["end"])
        zh = _tsv_cell(seg.get("text", ""))
        ep_id = str(seg.get("ep_id") or _resolve_ep_id_for_ts(st, eps))
        spk_cl = str(seg.get("speaker_cluster") or "").strip()

        if idx + 1 < len(raw_segs):
            nxt_st = float(raw_segs[idx + 1]["start"])
            eff_ceil = min(nxt_st - lead_gap, et + max_overhang)
        else:
            end_bound = video_dur if video_dur > st else (et + max_overhang)
            eff_ceil = min(end_bound, et + max_overhang)
        avail_s = round(max(0.15, eff_ceil - st), 3)
        max_syl, impossible_slot = compute_cue_budget(avail_s, cap_short=cap_short, cap_norm=cap_norm)

        gap_prev = round(max(0.0, st - prev_end), 3) if idx > 0 else 0.0
        scene_break = bool(idx == 0 or gap_prev >= 2.0 or (prev_ep is not None and ep_id != prev_ep))
        prev_end = et
        prev_ep = ep_id

        cands = cluster_map.get(spk_cl, []) if spk_cl else []
        if cands:
            spk_hint = cands[0]
        elif seg.get("speaker") and str(seg["speaker"]).strip():
            spk_hint = str(seg["speaker"]).strip()
        else:
            spk_hint = "UNK"
        if spk_hint != "UNK" and spk_hint not in seen_speakers:
            seen_speakers.append(spk_hint)

        hits = _match_glossary_hits(zh, glossary_entries)
        for h_ent in hits:
            gk = (h_ent["zh"], h_ent["vi"])
            if gk not in seen_gloss_keys:
                seen_gloss_keys.add(gk)
                unit_glossary_hits.append(h_ent)

        cues.append({
            "id": cid,
            "ep_id": ep_id,
            "start": round(st, 3),
            "end": round(et, 3),
            "dur": round(max(0.0, et - st), 3),
            "avail_s": avail_s,
            "max_syl": max_syl,
            "impossible_slot": impossible_slot,
            "gap_prev_s": gap_prev,
            "scene_break": scene_break,
            "speaker_cluster": spk_cl,
            "speaker_hint": spk_hint,
            "glossary_hits": [f"{h_ent['zh']}={h_ent['tts_text'] or h_ent['vi']}" for h_ent in hits],
            "zh_text": zh,
        })

    # Active cast: union of unit_ctx active_cast + seen speaker hints (or all chars if neither)
    active_ids_ordered: list[str] = []
    for sid in active_cast_ctx + seen_speakers:
        if sid not in active_ids_ordered:
            active_ids_ordered.append(sid)
    if not active_ids_ordered:
        active_ids_ordered = [str(ch.get("speaker_id")) for ch in chars if ch.get("speaker_id")]

    char_by_id = {str(ch.get("speaker_id")): ch for ch in chars if ch.get("speaker_id")}
    active_cast = [char_by_id[sid] for sid in active_ids_ordered if sid in char_by_id]
    relevant_pronouns = _filter_pronoun_matrix(bible, unit_bounds, active_ids=set(active_ids_ordered) if active_ids_ordered else None)

    # Previous unit tail_cues (last 5 cues)
    prev_tail_cues: list[dict[str, Any]] = []
    prev_unit_name = str(unit_ctx.get("prev_unit") or "").strip()
    if not prev_unit_name:
        unit_candidates = set(units_ctx.keys())
        if hub is not None and (hub / "units").is_dir():
            unit_candidates.update(p.name for p in (hub / "units").iterdir() if p.is_dir())
        unit_candidates.add(unit_slug)
        all_unit_names = sorted(unit_candidates)
        if unit_slug in all_unit_names:
            pos = all_unit_names.index(unit_slug)
            if pos > 0:
                prev_unit_name = all_unit_names[pos - 1]
    if prev_unit_name and prev_unit_name in units_ctx:
        prev_tail_cues = list((units_ctx[prev_unit_name].get("tail_cues") or [])[-5:])

    # Relevant pronoun_shifts for this unit (or earlier arcs)
    all_shifts = series_ctx.get("pronoun_shifts") or []
    unit_shifts = [
        sh for sh in all_shifts
        if isinstance(sh, dict) and (not sh.get("unit") or sh.get("unit") == unit_slug)
    ]

    return {
        "unit_slug": unit_slug,
        "hub": str(hub) if hub else None,
        "video_dur": video_dur,
        "bible": bible,
        "series_cfg": scfg,
        "series_ctx": series_ctx,
        "unit_ctx": unit_ctx,
        "unit_bounds": list(unit_bounds) if unit_bounds else None,
        "allow_multi_voice": allow_multi_voice,
        "house_voice": house_voice,
        "pacing_cfg": {
            **pacing_cfg,
            "lead_gap_s": lead_gap,
            "max_overhang_s": max_overhang,
            "cap_norm": round(cap_norm, 3),
            "cap_short": round(cap_short, 3),
        },
        "active_cast": active_cast,
        "pronoun_rules": relevant_pronouns,
        "pronoun_shifts": unit_shifts,
        "unit_glossary_hits": unit_glossary_hits,
        "prev_unit": prev_unit_name or None,
        "prev_tail_cues": prev_tail_cues,
        "cues": cues,
    }


def _format_translator_context_md(pkt: dict[str, Any], chunk_files: list[str]) -> str:
    bible = pkt["bible"]
    scfg = pkt["series_cfg"]
    series_ctx = pkt["series_ctx"]
    unit_ctx = pkt["unit_ctx"]
    title = str(scfg.get("title_vi") or bible.get("title_vi") or bible.get("series_slug") or pkt["unit_slug"])
    cues = pkt["cues"]
    n_imp = sum(1 for c in cues if c["impossible_slot"])

    lines: list[str] = [
        f"# Translator Context: `{pkt['unit_slug']}` ({title})",
        "",
        f"- **Cues:** `{len(cues)}` (`impossible_slot`: `{n_imp}`), **Chunks:** `{len(chunk_files)}` (`data/chunks/chunk_01.tsv` .. `chunk_{len(chunk_files):02d}.tsv`)",
        f"- **Voice:** `100% {pkt['house_voice']}` | **Pacing caps:** `cap_short={pkt['pacing_cfg']['cap_short']}x` (1-2 syl floors `0.52s`/`0.68s`), `cap_norm={pkt['pacing_cfg']['cap_norm']}x`",
    ]
    if series_ctx.get("story_arc"):
        lines.append(f"- **Series Arc:** {series_ctx['story_arc']}")
    if unit_ctx.get("summary"):
        lines.append(f"- **Unit Summary:** {unit_ctx['summary']}")
    if unit_ctx.get("tone_notes"):
        lines.append(f"- **Tone Notes:** {unit_ctx['tone_notes']}")

    if pkt["pronoun_shifts"]:
        lines += ["", "## Pronoun Shifts", ""]
        for sh in pkt["pronoun_shifts"]:
            lines.append(
                f"- `{sh.get('ep', '?')}` @ `{sh.get('time_s', '?')}s` "
                f"`{sh.get('from_speaker', '?')} -> {sh.get('to_speaker', '?')}`: {sh.get('rule', '')}"
            )

    lines += ["", "## Active Cast (Use Exact `speaker_id`)", "", "| `speaker_id` | Name (VI) | Self Pronoun | Speech Style / Notes |", "|---|---|---|---|"]
    if pkt["active_cast"]:
        for ch in pkt["active_cast"]:
            style = str(ch.get("speech_style") or ch.get("notes") or "").strip()
            lines.append(
                f"| `{ch['speaker_id']}` | {ch.get('name_vi') or ch.get('name_zh') or ''} | "
                f"`{ch.get('default_self_pronoun', '')}` | {style} |"
            )
    else:
        lines.append("| `UNK` | Unknown | `tôi` | Resolve from context |")

    if pkt["pronoun_rules"]:
        lines += ["", "## Active Pronoun Matrix", "", "| From | To | Self | Address | Context |", "|---|---|---|---|---|"]
        for r in pkt["pronoun_rules"]:
            lines.append(
                f"| `{r.get('from_speaker', '')}` | `{r.get('to_speaker', '')}` | "
                f"`{r.get('self_pronoun', '')}` | `{r.get('address_pronoun', '')}` | {r.get('context', '')} |"
            )

    if pkt["unit_glossary_hits"]:
        lines += ["", "## Glossary Terms Hit In This Unit", "", "| ZH | VI (`sub_text`) | TTS (`tts_text`) |", "|---|---|---|"]
        for g in pkt["unit_glossary_hits"]:
            lines.append(f"| `{g['zh']}` | {g['vi']} | {g['tts_text']} |")

    if pkt["prev_tail_cues"]:
        lines += ["", f"## Continuity: Last {len(pkt['prev_tail_cues'])} Cues From `{pkt.get('prev_unit') or 'prev_unit'}`", ""]
        for tc in pkt["prev_tail_cues"]:
            lines.append(f"- `[{tc.get('ep_id', '')}] {tc.get('speaker', '')}`: {tc.get('zh_text', '')} -> {tc.get('sub_text', '')}")

    lines += [
        "",
        "## Strict 4-Column TSV Output Rules",
        "1. Write ONLY 4-column TSV `id\\tspeaker\\tsub_text\\ttts_text` into `data/chunks/chunk_XX_draft.tsv` (no markdown code fences, keep every `id`).",
        "2. Keep `tts_text` syllable count `<= max_syl` per row and end EVERY `tts_text` with `.`, `!`, `?`, or `…` (never `...` or `,,`).",
        "3. Wrap mixed alphanumeric tokens (`A1`, `3FS`) in `<en>...</en>` inside `tts_text`; keep `sub_text` clean without `<en>` tags.",
        "4. Use `[DROP]` in `sub_text` & `tts_text` ONLY when `impossible_slot=YES` (never drop normal dialogue).",
        "5. Use `[MERGE_PREV]` in `sub_text` & `tts_text` ONLY for tight same-speaker split fragments (`gap <= 1.2s`); never invent timestamps.",
        "",
    ]
    return "\n".join(lines)


def _format_worksheet_row(c: dict[str, Any]) -> str:
    return "\t".join([
        str(c["id"]),
        c["ep_id"],
        "YES" if c["scene_break"] else "NO",
        f"{c['avail_s']:.2f}",
        str(c["max_syl"]),
        "YES" if c["impossible_slot"] else "NO",
        c["speaker_hint"],
        "; ".join(c["glossary_hits"]) if c["glossary_hits"] else "-",
        c["zh_text"],
    ])


def cmd_prep(unit_dir: str | Path, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP) -> dict[str, Any]:
    ws = Path(os.path.abspath(str(unit_dir)))
    hub = resolve_hub_for_unit(ws)
    pkt = _build_cue_packets(ws, hub)
    cues = pkt["cues"]
    chunk_sz = max(1, int(chunk_size))
    ov = max(0, int(overlap))

    chunks_dir = ws / "data" / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale chunk_XX.tsv sources without touching *_draft.tsv
    for old in chunks_dir.glob("chunk_*.tsv"):
        if not old.name.endswith("_draft.tsv"):
            with contextlib.suppress(OSError):
                old.unlink()

    ws_header = "id\tep_id\tscene_break\tavail_s\tmax_syl\timpossible_slot\tspeaker_hint\tglossary_hits\tzh_text"
    full_lines = [ws_header] + [_format_worksheet_row(c) for c in cues]
    worksheet_path = ws / "data" / "02_translation_worksheet.tsv"
    _atomic_write_text(worksheet_path, "\n".join(full_lines) + "\n")

    chunk_meta: list[dict[str, Any]] = []
    chunk_files: list[str] = []
    n_chunks = max(1, math.ceil(len(cues) / chunk_sz))
    for ci in range(n_chunks):
        s_idx = ci * chunk_sz
        e_idx = min(len(cues), s_idx + chunk_sz)
        sub_cues = cues[s_idx:e_idx]
        fname = f"chunk_{ci + 1:02d}.tsv"
        fpath = chunks_dir / fname
        c_lines: list[str] = []
        if ci > 0 and ov > 0:
            prev_slice = cues[max(0, s_idx - ov):s_idx]
            c_lines.append("# CONTEXT_OVERLAP (READ-ONLY — DO NOT TRANSLATE THESE OVERLAP LINES)")
            for pc in prev_slice:
                c_lines.append(f"# id={pc['id']} | ep={pc['ep_id']} | spk={pc['speaker_hint']} | zh={pc['zh_text']}")
        c_lines.append(ws_header)
        c_lines.extend(_format_worksheet_row(c) for c in sub_cues)
        _atomic_write_text(fpath, "\n".join(c_lines) + "\n")
        chunk_files.append(fname)
        chunk_meta.append({
            "file": f"data/chunks/{fname}",
            "draft_file": f"data/chunks/chunk_{ci + 1:02d}_draft.tsv",
            "cue_ids": [c["id"] for c in sub_cues],
            "count": len(sub_cues),
        })

    packet_out = {
        "schema_version": "3.4.0",
        "unit": pkt["unit_slug"],
        "hub": pkt["hub"],
        "video_duration_s": pkt["video_dur"],
        "house_voice": pkt["house_voice"],
        "allow_multi_voice": pkt["allow_multi_voice"],
        "pacing_cfg": pkt["pacing_cfg"],
        "unit_bounds": pkt["unit_bounds"],
        "active_cast": pkt["active_cast"],
        "pronoun_rules": pkt["pronoun_rules"],
        "pronoun_shifts": pkt["pronoun_shifts"],
        "glossary_hits": pkt["unit_glossary_hits"],
        "prev_unit": pkt["prev_unit"],
        "prev_tail_cues": pkt["prev_tail_cues"],
        "chunks": chunk_meta,
        "cues": cues,
    }
    packet_path = ws / "data" / "02_translation_packet.json"
    _atomic_write_json(packet_path, packet_out)

    ctx_md_path = ws / "data" / "02_translator_context.md"
    _atomic_write_text(ctx_md_path, _format_translator_context_md(pkt, chunk_files))

    n_imp = sum(1 for c in cues if c["impossible_slot"])
    print(
        f"[prep] {pkt['unit_slug']}: cues={len(cues)} impossible_slot={n_imp} "
        f"chunks={len(chunk_files)} active_cast={len(pkt['active_cast'])} "
        f"glossary_hits={len(pkt['unit_glossary_hits'])} ctx_bytes={ctx_md_path.stat().st_size}",
        flush=True,
    )
    return packet_out


# ----------------------------------------------------------------- Subcommand 3: apply
def parse_draft_tsv(raw_text: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse 4-col (or 3-col) draft TSV, tolerating BOM, CRLF, comments, headers, and markdown fences."""
    text = (raw_text or "").lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(text.split("\n"), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("```"):
            continue
        cols = raw_line.split("\t")
        c0 = cols[0].strip().lstrip("\ufeff")
        if c0.lower() == "id" and len(cols) >= 3:
            continue
        if len(cols) < 3:
            errors.append({"id": None, "line": line_no, "reason": f"malformed_tsv_columns({len(cols)} < 3): {line[:80]}"})
            continue
        try:
            cid = int(c0)
        except ValueError:
            errors.append({"id": None, "line": line_no, "reason": f"non_integer_cue_id: {c0!r}"})
            continue
        spk = cols[1].strip()
        sub = cols[2].strip()
        tts = cols[3].strip() if len(cols) >= 4 and cols[3].strip() else sub
        rows.append({"id": cid, "speaker": spk, "sub_text": sub, "tts_text": tts})
    return rows, errors


def _apply_text_hygiene(sub: str, tts: str) -> tuple[str, str]:
    def _clean_common(s: str) -> str:
        s = re.sub(r"…{2,}|\.{3,}", "…", s)
        s = re.sub(r"(?:,\s*){2,}", ", ", s)
        s = re.sub(r"[ \t]{2,}", " ", s)
        return s.strip()

    sub_c = _clean_common(sub)
    tts_c = _clean_common(tts)

    # Wrap unwrapped ALPHANUM_MIXED_RE tokens outside <en>...</en> in tts_text
    parts = re.split(r"(<en>.*?</en>)", tts_c)
    for i in range(0, len(parts), 2):
        parts[i] = vbs.ALPHANUM_MIXED_RE.sub(lambda m: f"<en>{m.group(0)}</en>", parts[i])
    tts_c = "".join(parts)
    return sub_c, tts_c


def _normalize_speaker(
    raw_spk: str,
    fallback_hint: str,
    alias_map: dict[str, str],
) -> str:
    cand = (raw_spk or "").strip()
    if not cand or cand.upper() in ("UNK", "[MERGE_PREV]", "[DROP]"):
        cand = (fallback_hint or "").strip() or "UNK"
    mapped = alias_map.get(cand.lower())
    return mapped if mapped else cand


def _write_unit_glossary_md(
    ws: Path,
    pkt: dict[str, Any],
    script_segs: list[dict[str, Any]],
) -> None:
    slug = pkt["unit_slug"]
    lines = [
        f"# 02 — Glossary, Character Pronouns & TTS Pronunciation Rules (`{slug}`)",
        "",
        f"- **Voice Contract:** `100% {pkt['house_voice']}` (`{len(script_segs)}` cues)",
        "",
        "## 1. Active Cast & Pronouns",
        "| Speaker ID | Name (VI) | Default Self | Notes |",
        "|---|---|---|---|",
    ]
    for ch in pkt["active_cast"]:
        lines.append(
            f"| `{ch['speaker_id']}` | {ch.get('name_vi') or ch.get('name_zh') or ''} | "
            f"`{ch.get('default_self_pronoun', '')}` | {ch.get('speech_style') or ch.get('notes') or ''} |"
        )
    if pkt["pronoun_rules"]:
        lines += ["", "## 2. Pronoun Matrix", "| From | To | Self | Address | Context |", "|---|---|---|---|---|"]
        for r in pkt["pronoun_rules"]:
            lines.append(
                f"| `{r.get('from_speaker', '')}` | `{r.get('to_speaker', '')}` | "
                f"`{r.get('self_pronoun', '')}` | `{r.get('address_pronoun', '')}` | {r.get('context', '')} |"
            )
    if pkt["unit_glossary_hits"]:
        lines += ["", "## 3. Domain & Character Glossary", "| ZH | VI (`sub_text`) | TTS (`tts_text`) |", "|---|---|---|"]
        for g in pkt["unit_glossary_hits"]:
            lines.append(f"| `{g['zh']}` | {g['vi']} | {g['tts_text']} |")

    en_tokens = sorted({tok for seg in script_segs for tok in re.findall(r"<en>(.*?)</en>", seg.get("tts_text") or "")})
    if en_tokens:
        lines += ["", "## 4. `<en>...</en>` Alphanumeric / Foreign Tokens", ""]
        lines.extend(f"- `<en>{tok}</en>`" for tok in en_tokens)

    _atomic_write_text(ws / "02_glossary_and_pronunciation.md", "\n".join(lines) + "\n")


def _update_series_context_tail_cues(
    hub: Path | None,
    unit_slug: str,
    script_segs: list[dict[str, Any]],
) -> None:
    if hub is None:
        return
    ctx_path = hub / "config" / "series_context.json"
    lock_path = hub / "config" / ".series_context.lock"
    tail = [
        {
            "id": seg["id"],
            "ep_id": seg.get("ep_id", "ep01"),
            "speaker": seg.get("speaker", ""),
            "zh_text": seg.get("zh_text", ""),
            "sub_text": seg.get("sub_text", ""),
        }
        for seg in script_segs[-5:]
    ]
    lock_ctx = ap.file_lock(lock_path, label="series_context") if (ap is not None and hasattr(ap, "file_lock")) else contextlib.nullcontext()
    with lock_ctx:
        ctx = _load_json(ctx_path, {}) or {}
        if not isinstance(ctx, dict):
            ctx = {}
        units = ctx.setdefault("units", {})
        u_entry = units.setdefault(unit_slug, {})
        if not isinstance(u_entry, dict):
            u_entry = {}
            units[unit_slug] = u_entry
        u_entry["tail_cues"] = tail
        _atomic_write_json(ctx_path, ctx)


def _merge_draft_chunks(ws: Path) -> tuple[Path | None, list[dict[str, Any]]]:
    chunks_dir = ws / "data" / "chunks"
    if not chunks_dir.is_dir():
        return None, []
    draft_files = sorted(
        p for p in chunks_dir.glob("chunk_*_draft.tsv")
        if p.is_file()
    )
    if not draft_files:
        return None, []
    merged_rows: list[str] = ["id\tspeaker\tsub_text\ttts_text"]
    seen_ids: set[int] = set()
    chunk_parse_errors: list[dict[str, Any]] = []
    for df in draft_files:
        rows, parse_errs = parse_draft_tsv(df.read_text(encoding="utf-8", errors="replace"))
        for err in parse_errs:
            chunk_parse_errors.append({
                "id": err.get("id"),
                "raw_ids": [],
                "file": df.name,
                "line": err.get("line"),
                "reasons": [err.get("reason", "malformed_chunk_row")],
            })
        for r in rows:
            if r["id"] in seen_ids:
                continue
            seen_ids.add(r["id"])
            merged_rows.append("\t".join([str(r["id"]), r["speaker"], r["sub_text"], r["tts_text"]]))
    out_draft = ws / "data" / "02_translation_draft.tsv"
    _atomic_write_text(out_draft, "\n".join(merged_rows) + "\n")
    return out_draft, chunk_parse_errors


def _collect_validation_fix_items(
    ws: Path,
    script_segs: list[dict[str, Any]],
    cue_by_id: dict[int, dict[str, Any]],
    video_dur: float,
    pacing_cfg: dict[str, Any],
    spk_map: dict[str, str],
) -> tuple[list[dict[str, Any]], bool, list[dict[str, Any]]]:
    """Run validate_bilingual_script.py + per-cue/group diagnostics, returning (fix_items, gate_passed_100, failed_checks)."""
    val_py = os.path.join(_HERE, "validate_bilingual_script.py")
    res = subprocess.run(
        [sys.executable, val_py, "--workspace", str(ws)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if res.stdout:
        print(res.stdout, end="", flush=True)
    if res.stderr:
        print(res.stderr, end="", file=sys.stderr, flush=True)

    gate = _load_json(ws / ".cicd" / "stage_2_gate.json", {}) or {}
    gate_ok = bool(res.returncode == 0 and gate.get("status") == "PASS" and float(gate.get("score", 0.0)) >= 100.0)
    failed_checks = [
        {"id": c.get("id"), "detail": c.get("detail")}
        for c in (gate.get("checks") or [])
        if isinstance(c, dict) and not c.get("passed")
    ]
    failed_check_ids = {str(c.get("id")) for c in failed_checks}

    lead_gap = float(pacing_cfg.get("lead_gap_s", 0.05))
    max_overhang = float(pacing_cfg.get("max_overhang_s", 1.20))
    cap_norm = max(1.05, float(pacing_cfg.get("max_tempo", 1.28)) - 0.02)
    cap_short = max(1.05, float(pacing_cfg.get("max_tempo_short", 1.32)) - 0.10)

    by_draft_id: dict[int, dict[str, Any]] = {}

    def _add_fail(
        seg: dict[str, Any],
        reason: str,
        avail_s: float | None = None,
        hint: str | None = None,
        group_raw_ids: list[int] | None = None,
    ) -> None:
        raw_ids = seg.get("raw_ids") or [seg["id"]]
        did = int(raw_ids[0])
        base_cue = cue_by_id.get(did) or {}
        eff_avail = avail_s if avail_s is not None else float(base_cue.get("avail_s", max(0.15, float(seg["end"]) - float(seg["start"]))))
        target_max_syl, _ = compute_cue_budget(eff_avail, cap_short=cap_short, cap_norm=cap_norm)
        cur_syl = vbs.count_tts_syllables(seg.get("tts_text") or "")
        entry = by_draft_id.setdefault(did, {
            "id": did,
            "raw_ids": list(raw_ids),
            "reasons": [],
            "avail_s": round(eff_avail, 3),
            "current_syl": cur_syl,
            "target_max_syl": target_max_syl,
            "zh_text": seg.get("zh_text", ""),
            "sub_text": seg.get("sub_text", ""),
            "tts_text": seg.get("tts_text", ""),
        })
        if reason not in entry["reasons"]:
            entry["reasons"].append(reason)
        if hint and not entry.get("hint"):
            entry["hint"] = hint
        if group_raw_ids:
            entry["group_raw_ids"] = list(group_raw_ids)

    syl_rate_ranked: list[tuple[float, float, dict[str, Any]]] = []
    for idx, seg in enumerate(script_segs):
        sub = (seg.get("sub_text") or "").strip()
        tts = (seg.get("tts_text") or "").strip()
        st = float(seg.get("start", 0.0))
        et = float(seg.get("end", 0.0))
        dur = et - st
        if idx + 1 < len(script_segs):
            nxt_st = float(script_segs[idx + 1]["start"])
            eff_dur = max(dur, min(nxt_st - lead_gap, et + max_overhang) - st)
        else:
            end_bound = video_dur if video_dur > st else (et + max_overhang)
            eff_dur = max(dur, min(end_bound, et + max_overhang) - st)

        if vbs.CJK_RE.search(sub) or vbs.CJK_RE.search(tts):
            _add_fail(seg, "cjk_or_korean_char_in_text", eff_dur)
        if ",," in sub or ",," in tts:
            _add_fail(seg, "double_comma_syntax", eff_dur)
        if vbs.ALPHANUM_MIXED_RE.search(vbs.strip_en_tags(tts)):
            _add_fail(seg, "unwrapped_alphanum_outside_en", eff_dur)
        if len(sub) > 96:
            _add_fail(seg, f"sub_text_too_long({len(sub)}>96)", eff_dur)
        words = len(sub.split())
        syl_rate = words / max(0.15, eff_dur)
        syl_rate_ranked.append((syl_rate, eff_dur, seg))
        if syl_rate > 6.8:
            _add_fail(seg, f"syl_rate_exceeded({syl_rate:.2f}>6.8)", eff_dur)

    # Exact group & single-line TTS duration budget check
    groups = vbs.group_script_utterances_v3(
        script_segs,
        max_gap_s=float(pacing_cfg.get("group_max_gap_s", 0.12)),
        max_clauses=int(pacing_cfg.get("max_group_clauses", 3)),
        max_span_s=float(pacing_cfg.get("max_group_span_s", 4.5)),
        spk_map=spk_map,
        default_voice=str(pacing_cfg.get("voice") or DEFAULT_VOICE),
    )
    for gi, g in enumerate(groups):
        g_st = float(script_segs[g[0]]["start"])
        g_et = float(script_segs[g[-1]]["end"])
        if gi + 1 < len(groups):
            nxt_g_st = float(script_segs[groups[gi + 1][0]]["start"])
            eff_ceil = min(nxt_g_st - lead_gap, g_et + max_overhang)
        else:
            nxt_g_st = video_dur if video_dur > g_st else (g_et + max_overhang)
            eff_ceil = min(nxt_g_st, g_et + max_overhang)
        avail = max(0.15, eff_ceil - g_st)
        joined_tts = " ".join((script_segs[i].get("tts_text") or "").strip() for i in g).strip()
        if not joined_tts:
            continue
        est_s = vbs.estimate_vieneu_tts_seconds(joined_tts)
        syls = vbs.count_tts_syllables(joined_tts)
        cap = cap_short if syls <= 2 else cap_norm
        ratio = est_s / avail
        if ratio > cap:
            group_rids = [int((script_segs[i].get("raw_ids") or [script_segs[i]["id"]])[0]) for i in g]
            is_multi = len(g) > 1
            reason_str = (
                f"tts_duration_overflow(group={group_rids}, {est_s:.2f}s/{avail:.2f}s={ratio:.2f}x>{cap:.2f}x)"
                if is_multi
                else f"tts_duration_overflow({est_s:.2f}s/{avail:.2f}s={ratio:.2f}x>{cap:.2f}x)"
            )
            hint_str = "end earlier cue tts_text with '.'/'?'/'!'/'…' or trim" if is_multi else None
            for seg_idx in g:
                _add_fail(
                    script_segs[seg_idx],
                    reason_str,
                    avail_s=avail if not is_multi else None,
                    hint=hint_str,
                    group_raw_ids=group_rids if is_multi else None,
                )

    if "live_seag2p_ipa_compilation" in failed_check_ids:
        try:
            from vieneu_utils.phonemize_text import phonemize_text_with_emotions
            for seg in script_segs:
                try:
                    ipa = phonemize_text_with_emotions(seg.get("tts_text") or "")
                except Exception:
                    ipa = ""
                if not ipa or not str(ipa).strip():
                    _add_fail(seg, "ipa_phonemize_empty")
        except Exception:
            pass

    if "syllable_and_tts_duration_budget" in failed_check_ids and not by_draft_id and syl_rate_ranked:
        for sr_val, eff_dur, seg in sorted(syl_rate_ranked, key=lambda x: x[0], reverse=True)[:5]:
            _add_fail(seg, f"mean_syl_rate_trim_candidate({sr_val:.2f} syl/s)", eff_dur)

    items = sorted(by_draft_id.values(), key=lambda x: x["id"])
    return items, gate_ok, failed_checks


def cmd_apply(
    unit_dir: str | Path,
    draft_path: str | Path | None = None,
    no_validate: bool = False,
    from_chunks: bool = False,
) -> int:
    ws = Path(os.path.abspath(str(unit_dir)))
    hub = resolve_hub_for_unit(ws)

    # Ensure packet exists (build on the fly if prep wasn't run)
    pkt = _build_cue_packets(ws, hub)
    cues = pkt["cues"]
    cue_by_id = {c["id"]: c for c in cues}

    chunk_parse_errors: list[dict[str, Any]] = []
    if draft_path is not None:
        dpath = Path(os.path.abspath(str(draft_path)))
    else:
        draft_p = ws / "data" / "02_translation_draft.tsv"
        chunks_dir = ws / "data" / "chunks"
        chunk_files = sorted(p for p in chunks_dir.glob("chunk_*_draft.tsv") if p.is_file()) if chunks_dir.is_dir() else []
        should_merge_chunks = bool(chunk_files) and (
            from_chunks
            or not draft_p.is_file()
            or max(p.stat().st_mtime for p in chunk_files) > (draft_p.stat().st_mtime + 1e-6)
        )
        if should_merge_chunks:
            merged_from_chunks, chunk_parse_errors = _merge_draft_chunks(ws)
            dpath = merged_from_chunks if merged_from_chunks is not None else draft_p
        else:
            dpath = draft_p

    if not dpath.is_file():
        raise FileNotFoundError(f"Draft TSV not found at {dpath} (and no data/chunks/chunk_*_draft.tsv)")

    rows, parse_errors = parse_draft_tsv(dpath.read_text(encoding="utf-8", errors="replace"))
    chars = _all_characters(pkt["bible"], pkt["series_ctx"])
    active_ids = [str(ch.get("speaker_id")) for ch in pkt["active_cast"] if ch.get("speaker_id")]
    alias_map, _ = _build_speaker_alias_map(chars, active_cast_ids=active_ids)
    _, spk_map = vbs._load_stage3_pacing_cfg(str(ws))

    struct_errors: list[dict[str, Any]] = list(chunk_parse_errors) + list(parse_errors)
    row_by_id: dict[int, dict[str, Any]] = {}
    for r in rows:
        cid = r["id"]
        if cid not in cue_by_id:
            struct_errors.append({"id": cid, "raw_ids": [cid], "reasons": [f"unknown_cue_id({cid})"]})
            continue
        if cid in row_by_id:
            struct_errors.append({"id": cid, "raw_ids": [cid], "reasons": [f"duplicate_cue_id({cid})"]})
            continue
        row_by_id[cid] = r

    for c in cues:
        if c["id"] not in row_by_id:
            struct_errors.append({
                "id": c["id"],
                "raw_ids": [c["id"]],
                "reasons": ["missing_cue_id"],
                "avail_s": c["avail_s"],
                "current_syl": 0,
                "target_max_syl": c["max_syl"],
                "zh_text": c["zh_text"],
            })

    kept: list[dict[str, Any]] = []
    for c in cues:
        r = row_by_id.get(c["id"])
        if r is None:
            continue
        sub_raw = r["sub_text"]
        tts_raw = r["tts_text"]

        if sub_raw.strip().upper() == "[DROP]" or tts_raw.strip().upper() == "[DROP]":
            if not c["impossible_slot"]:
                struct_errors.append({
                    "id": c["id"],
                    "raw_ids": [c["id"]],
                    "reasons": [f"illegal_drop(avail_s={c['avail_s']:.2f}s >= 0.43s, max_syl={c['max_syl']})"],
                    "avail_s": c["avail_s"],
                    "current_syl": 0,
                    "target_max_syl": c["max_syl"],
                    "zh_text": c["zh_text"],
                    "sub_text": sub_raw,
                    "tts_text": tts_raw,
                })
            continue

        if sub_raw.strip().upper().startswith("[MERGE_PREV]") or tts_raw.strip().upper().startswith("[MERGE_PREV]"):
            norm_spk = _normalize_speaker(r["speaker"], c["speaker_hint"], alias_map)
            spk_raw_u = r["speaker"].strip().upper()
            if not kept:
                struct_errors.append({
                    "id": c["id"], "raw_ids": [c["id"]], "reasons": ["illegal_merge(no_previous_cue)"],
                    "avail_s": c["avail_s"], "target_max_syl": c["max_syl"], "zh_text": c["zh_text"],
                })
                continue
            prev = kept[-1]
            spk_compat = (not r["speaker"].strip()) or (spk_raw_u in ("[MERGE_PREV]", "UNK")) or (norm_spk == prev["speaker"])
            gap = c["start"] - prev["end"]
            merged_span = c["end"] - prev["start"]
            if not spk_compat or gap > 1.2 + 1e-6 or merged_span > 6.0 + 1e-6:
                struct_errors.append({
                    "id": c["id"],
                    "raw_ids": [c["id"]],
                    "reasons": [f"illegal_merge(spk_compat={spk_compat}, gap={gap:.2f}s, span={merged_span:.2f}s)"],
                    "avail_s": c["avail_s"],
                    "target_max_syl": c["max_syl"],
                    "zh_text": c["zh_text"],
                    "sub_text": sub_raw,
                    "tts_text": tts_raw,
                })
                continue

            prev["end"] = c["end"]
            prev["zh_text"] = (prev["zh_text"] + " " + c["zh_text"]).strip()
            prev["raw_ids"].append(c["id"])
            tail_sub = re.sub(r"^\[MERGE_PREV\]\s*", "", sub_raw.strip(), flags=re.IGNORECASE).strip()
            tail_tts = re.sub(r"^\[MERGE_PREV\]\s*", "", tts_raw.strip(), flags=re.IGNORECASE).strip()
            if tail_sub:
                prev["sub_text"] = f"{prev['sub_text']} {tail_sub}".strip()
            if tail_tts:
                prev["tts_text"] = f"{prev['tts_text']} {tail_tts}".strip()
            prev["sub_text"], prev["tts_text"] = _apply_text_hygiene(prev["sub_text"], prev["tts_text"])
            continue

        spk_norm = _normalize_speaker(r["speaker"], c["speaker_hint"], alias_map)
        sub_h, tts_h = _apply_text_hygiene(sub_raw, tts_raw)
        voice = str(spk_map.get(spk_norm) or pkt["house_voice"]) if pkt["allow_multi_voice"] else pkt["house_voice"]
        kept.append({
            "id": len(kept) + 1,
            "raw_ids": [c["id"]],
            "ep_id": c["ep_id"],
            "start": c["start"],
            "end": c["end"],
            "speaker": spk_norm,
            "voice": voice,
            "zh_text": c["zh_text"],
            "sub_text": sub_h,
            "tts_text": tts_h,
        })

    # Re-index cleanly 1..M
    for idx_k, seg in enumerate(kept, start=1):
        seg["id"] = idx_k

    script_path = ws / "data" / "02_bilingual_script.json"
    _atomic_write_json(script_path, kept)
    _write_unit_glossary_md(ws, pkt, kept)

    fixlist_path = ws / "data" / "02_translation_fixlist.json"

    if struct_errors:
        _atomic_write_json(fixlist_path, {
            "unit": pkt["unit_slug"],
            "total_failures": len(struct_errors),
            "failed_checks": [{"id": "structural_draft_merge", "detail": f"{len(struct_errors)} structural draft error(s)"}],
            "items": struct_errors,
        })
        print(f"[apply] FAILED structural checks ({len(struct_errors)} issue(s)) -> {fixlist_path}", file=sys.stderr, flush=True)
        return 2

    if no_validate:
        if fixlist_path.is_file():
            with contextlib.suppress(OSError):
                fixlist_path.unlink()
        print(f"[apply] wrote {len(kept)} cues (--no-validate) -> {script_path}", flush=True)
        return 0

    val_items, gate_ok, failed_checks = _collect_validation_fix_items(
        ws,
        kept,
        cue_by_id,
        video_dur=pkt["video_dur"],
        pacing_cfg={**pkt["pacing_cfg"], "voice": pkt["house_voice"]},
        spk_map=spk_map,
    )
    if val_items or not gate_ok:
        if not val_items:
            val_items = [{"id": None, "raw_ids": [], "reasons": ["stage_2_gate_failed_see_logs"]}]
        _atomic_write_json(fixlist_path, {
            "unit": pkt["unit_slug"],
            "total_failures": len(val_items),
            "failed_checks": failed_checks,
            "items": val_items,
        })
        print(f"[apply] FAILED Stage 2 validation ({len(val_items)} failing cue(s)) -> {fixlist_path}", file=sys.stderr, flush=True)
        return 2

    if fixlist_path.is_file():
        with contextlib.suppress(OSError):
            fixlist_path.unlink()
    _update_series_context_tail_cues(hub, pkt["unit_slug"], kept)
    print(f"[apply] PASS 100/100 ({len(kept)} cues) -> {script_path}", flush=True)
    return 0


# ----------------------------------------------------------------- Subcommand 4: patch
def _load_or_reconstruct_draft_rows(ws: Path) -> list[dict[str, Any]]:
    draft_p = ws / "data" / "02_translation_draft.tsv"
    if draft_p.is_file():
        rows, _ = parse_draft_tsv(draft_p.read_text(encoding="utf-8", errors="replace"))
        return rows
    merged, _ = _merge_draft_chunks(ws)
    if merged is not None and merged.is_file():
        rows, _ = parse_draft_tsv(merged.read_text(encoding="utf-8", errors="replace"))
        return rows
    script_p = ws / "data" / "02_bilingual_script.json"
    segs = _load_json(script_p, []) or []
    rows = []
    for seg in segs:
        rids = seg.get("raw_ids") or [seg["id"]]
        rows.append({
            "id": int(rids[0]),
            "speaker": str(seg.get("speaker") or ""),
            "sub_text": str(seg.get("sub_text") or ""),
            "tts_text": str(seg.get("tts_text") or ""),
        })
        for extra_id in rids[1:]:
            rows.append({
                "id": int(extra_id),
                "speaker": str(seg.get("speaker") or ""),
                "sub_text": "[MERGE_PREV]",
                "tts_text": "[MERGE_PREV]",
            })
    return rows


def cmd_patch(
    unit_dir: str | Path,
    fixes_path: str | Path,
    no_validate: bool = False,
) -> int:
    ws = Path(os.path.abspath(str(unit_dir)))
    f_path = Path(os.path.abspath(str(fixes_path)))
    if not f_path.is_file():
        raise FileNotFoundError(f"Fixes TSV not found: {f_path}")

    base_rows = _load_or_reconstruct_draft_rows(ws)
    fix_rows, fix_errs = parse_draft_tsv(f_path.read_text(encoding="utf-8", errors="replace"))
    if fix_errs:
        raise ValueError(f"Invalid rows in fixes TSV {f_path}: {fix_errs[:3]}")

    by_id: dict[int, dict[str, Any]] = {r["id"]: r for r in base_rows}
    for fr in fix_rows:
        by_id[fr["id"]] = fr

    ordered = [by_id[k] for k in sorted(by_id)]
    draft_p = ws / "data" / "02_translation_draft.tsv"
    out_lines = ["id\tspeaker\tsub_text\ttts_text"] + [
        "\t".join([str(r["id"]), r["speaker"], r["sub_text"], r["tts_text"]])
        for r in ordered
    ]
    _atomic_write_text(draft_p, "\n".join(out_lines) + "\n")
    print(f"[patch] updated {len(fix_rows)} cue(s) in {draft_p}; running apply...", flush=True)
    return cmd_apply(ws, draft_path=draft_p, no_validate=no_validate)


# ----------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="AICN Structured 3-Tier Translation CLI (v3.4.0)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_out = sub.add_parser("outline-input", help="Emit compact multi-unit Chinese OCR digest TSV")
    p_out.add_argument("--hub", required=True, help="Series Hub directory")
    p_out.add_argument("--out", default=None, help="Output TSV path (default: <hub>/data/01_series_outline_input.tsv)")
    p_out.add_argument("--units", default=None, help="Optional comma-separated unit names")

    p_prep = sub.add_parser("prep", help="Prepare compact translator context, packet JSON, and chunked TSVs")
    p_prep.add_argument("--unit", required=True, help="Unit workspace path")
    p_prep.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="Cues per chunk TSV (default: 55)")
    p_prep.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP, help="Read-only overlap cues per chunk (default: 5)")

    p_app = sub.add_parser("apply", help="Merge draft TSV(s), run auto-hygiene & Stage 2 validation")
    p_app.add_argument("--unit", required=True, help="Unit workspace path")
    p_app.add_argument("--draft", default=None, help="Optional 4-column draft TSV path")
    p_app.add_argument("--from-chunks", action="store_true", help="Force re-merging data/chunks/chunk_*_draft.tsv")
    p_app.add_argument("--no-validate", action="store_true", help="Skip validate_bilingual_script.py check")

    p_pat = sub.add_parser("patch", help="Surgically patch fixed cue IDs into 02_translation_draft.tsv and re-apply")
    p_pat.add_argument("--unit", required=True, help="Unit workspace path")
    p_pat.add_argument("--fixes", required=True, help="4-column TSV containing only fixed cue IDs")
    p_pat.add_argument("--no-validate", action="store_true", help="Skip validate_bilingual_script.py check")

    args = parser.parse_args(argv)
    if args.cmd == "outline-input":
        cmd_outline_input(args.hub, out_path=args.out, units_filter=args.units)
        return 0
    if args.cmd == "prep":
        cmd_prep(args.unit, chunk_size=args.chunk_size, overlap=args.overlap)
        return 0
    if args.cmd == "apply":
        return cmd_apply(args.unit, draft_path=args.draft, no_validate=args.no_validate, from_chunks=args.from_chunks)
    if args.cmd == "patch":
        return cmd_patch(args.unit, fixes_path=args.fixes, no_validate=args.no_validate)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
