#!/usr/bin/env python3
"""
Stage 1B: Extract visual audit keyframes (prioritizing Pass 2B recovered phone/whisper/high/low
segments and stratified checkpoints across the unit duration) and write data/01_extracted_audit_manifest.json
with SHA-256 hashes so verify_stage_1.py can enforce visual inspection in 01_visual_audit_notes.md.
"""
import argparse
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from cicd_gate import require_gate, sha256_file
try:
    import aicn_platform as ap
except ImportError:
    ap = None


def _load_contact_sheet_font(size: int):
    from PIL import ImageFont
    win_dir = os.environ.get("WINDIR", r"C:\Windows")
    candidates = [
        os.path.join(win_dir, "Fonts", "segoeui.ttf"),
        os.path.join(win_dir, "Fonts", "msyh.ttc"),
        os.path.join(win_dir, "Fonts", "arial.ttf"),
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for cp in candidates:
        if os.path.isfile(cp):
            try:
                return ImageFont.truetype(cp, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def build_contact_sheet(
    frame_items: list[dict],
    workspace: str,
    output_path: str,
    title: str = "AICN Contact Sheet",
    cols: int = 4,
) -> dict | None:
    """Compose a labeled cols-wide JPEG contact sheet from extracted frame items."""
    if not frame_items:
        return None
    try:
        from PIL import Image, ImageDraw, ImageOps
    except ImportError:
        return None

    ws_abs = os.path.abspath(workspace)
    out_abs = os.path.abspath(output_path)
    parent = os.path.dirname(out_abs)
    if parent:
        os.makedirs(parent, exist_ok=True)

    # Detect orientation from first readable frame
    tile_w, tile_h = 480, 270
    for item in frame_items:
        rel = str(item.get("rel_path") or "")
        cand = os.path.join(ws_abs, rel) if rel else str(item.get("path") or "")
        if cand and os.path.isfile(cand):
            try:
                with Image.open(cand) as probe_im:
                    fw, fh = probe_im.size
                if fh > fw:
                    tile_w, tile_h = 320, 568
                else:
                    tile_w, tile_h = 480, 270
                break
            except Exception:
                pass

    cols = max(1, int(cols))
    rows = max(1, math.ceil(len(frame_items) / cols))
    pad_x = 12
    pad_y = 12
    header_h = 44
    caption_h = 30
    cell_h = tile_h + caption_h
    sheet_w = cols * tile_w + (cols + 1) * pad_x
    sheet_h = header_h + rows * cell_h + (rows + 1) * pad_y

    sheet = Image.new("RGB", (sheet_w, sheet_h), (14, 16, 20))
    draw = ImageDraw.Draw(sheet)
    font_hdr = _load_contact_sheet_font(20)
    font_cap = _load_contact_sheet_font(14)

    draw.rectangle([0, 0, sheet_w, header_h], fill=(28, 32, 40))
    draw.text(
        (16, 10),
        f"{title} — {len(frame_items)} frames ({rows}x{cols})",
        fill=(245, 247, 250),
        font=font_hdr,
    )

    for idx, item in enumerate(frame_items, 1):
        r = (idx - 1) // cols
        c = (idx - 1) % cols
        x0 = pad_x + c * (tile_w + pad_x)
        y0 = header_h + pad_y + r * (cell_h + pad_y)
        rel = str(item.get("rel_path") or "")
        fpath = os.path.join(ws_abs, rel) if rel else str(item.get("path") or "")
        tile = None
        if fpath and os.path.isfile(fpath):
            try:
                with Image.open(fpath) as raw_im:
                    tile = ImageOps.pad(raw_im.convert("RGB"), (tile_w, tile_h), color=(14, 16, 20))
            except Exception:
                tile = None
        if tile is None:
            tile = Image.new("RGB", (tile_w, tile_h), (40, 24, 24))
        sheet.paste(tile, (x0, y0))

        draw.rectangle([x0, y0 + tile_h, x0 + tile_w, y0 + cell_h], fill=(24, 26, 32))
        fname = str(item.get("filename") or os.path.basename(fpath))
        ts = float(item.get("timestamp", 0.0))
        cap = f"#{idx:02d}  {fname}  (t={ts:.1f}s)"
        draw.text((x0 + 8, y0 + tile_h + 6), cap, fill=(235, 238, 242), font=font_cap)

    tmp_jpg = f"{out_abs}.{os.getpid()}.tmp.jpg"
    try:
        sheet.save(tmp_jpg, format="JPEG", quality=88)
        os.replace(tmp_jpg, out_abs)
    finally:
        if os.path.exists(tmp_jpg):
            try:
                os.remove(tmp_jpg)
            except OSError:
                pass

    rel_posix = os.path.relpath(out_abs, ws_abs).replace("\\", "/")
    return {
        "filename": os.path.basename(out_abs),
        "rel_path": rel_posix,
        "sha256": sha256_file(out_abs),
        "rows": rows,
        "cols": cols,
        "num_tiles": len(frame_items),
        "width": sheet.width,
        "height": sheet.height,
    }


def select_smart_timestamps(workspace: str, explicit_ts: str = "") -> list:
    if explicit_ts.strip():
        return sorted(set(round(float(x.strip()), 1) for x in explicit_ts.split(",") if x.strip()))

    profile_path = os.path.join(workspace, "data", "00_video_profile.json")
    asr_path = os.path.join(workspace, "data", "01_asr_raw_segments.json")
    dur = 600.0
    if os.path.exists(profile_path):
        with open(profile_path, "r", encoding="utf-8") as f:
            dur = float(json.load(f).get("duration", 600.0))

    # Priority 1: Pass 2B recovered lines (phone/radio/PA, high-pitch, whisper, low-voice)
    pass2b_priority = []
    pass2b_other = []
    if os.path.exists(asr_path):
        with open(asr_path, "r", encoding="utf-8") as f:
            asr_segs = json.load(f)
        for seg in asr_segs:
            src = str(seg.get("source", ""))
            if src.startswith("pass2b"):
                mid = round((float(seg["start"]) + float(seg["end"])) / 2.0, 1)
                cue = str(seg.get("cue_type", ""))
                if cue in ("phone_call", "mid_voice", "high_voice", "whisper", "low_voice"):
                    pass2b_priority.append(mid)
                else:
                    pass2b_other.append(mid)

    selected = []
    # Capture up to 8 diverse Pass 2B recovered lines spaced >= 4.0s apart
    for ts in pass2b_priority + pass2b_other:
        if 0.5 <= ts <= dur - 0.5 and all(abs(ts - s) >= 4.0 for s in selected):
            selected.append(ts)
        if len(selected) >= 8:
            break

    # Priority 2: Stratified checkpoints across unit duration to reach >= 12 frames total
    candidates = [
        round(dur * frac, 1)
        for frac in (0.03, 0.10, 0.18, 0.26, 0.34, 0.42, 0.50, 0.58, 0.66, 0.74, 0.82, 0.90, 0.95)
    ]
    min_spacing = min(12.0, max(1.0, dur * 0.05))
    for ts in candidates:
        if 0.5 <= ts <= dur - 0.5 and all(abs(ts - s) >= min_spacing for s in selected):
            selected.append(ts)
        if len(selected) >= 12:
            break

    # Backfill if very short clip still < 12 candidates and duration allows
    if len(selected) < 12 and dur >= 4.0:
        step = max(0.5, (dur - 1.0) / 12.0)
        t = 0.5
        while t <= dur - 0.5 and len(selected) < 12:
            rt = round(t, 1)
            if all(abs(rt - s) >= 0.4 for s in selected):
                selected.append(rt)
            t += step

    return sorted(selected)


def main():
    parser = argparse.ArgumentParser(description="Extract audit frames and generate SHA-256 audit manifest.")
    parser.add_argument("--video", required=False, default="", help="Source video path (defaults to source/master_source.mp4).")
    parser.add_argument("--workspace", required=True, help="Workspace path (workspace/<slug>).")
    parser.add_argument("--timestamps", default="", help="Optional comma-separated timestamps in seconds.")
    args = parser.parse_args()

    ws = os.path.abspath(args.workspace)
    require_gate(ws, 0)

    video = args.video
    if not video:
        cand = os.path.join(ws, "source", "master_source.mp4")
        if os.path.exists(cand):
            video = cand
        else:
            prof_p = os.path.join(ws, "data", "00_video_profile.json")
            if os.path.exists(prof_p):
                with open(prof_p, "r", encoding="utf-8") as f:
                    src_rel = json.load(f).get("source_video", "source/master_source.mp4")
                video = src_rel if os.path.isabs(src_rel) else os.path.join(ws, src_rel)
    if not video or not os.path.exists(video):
        sys.exit(f"[ERROR] Source video not found: {video}")

    out_dir = os.path.join(ws, "frames", "audit")
    os.makedirs(out_dir, exist_ok=True)
    ts_list = select_smart_timestamps(ws, args.timestamps)

    seen_names: set[str] = set()
    tasks: list[tuple[float, str]] = []
    for idx, ts in enumerate(ts_list):
        ts_int = int(round(ts))
        fname = f"frame_{ts_int:04d}s.jpg"
        if fname in seen_names:
            fname = f"frame_{idx:02d}_{ts_int:04d}s.jpg"
        seen_names.add(fname)
        tasks.append((ts, fname))

    def _extract_one(item: tuple[float, str]):
        ts, fname = item
        out_jpg = os.path.join(out_dir, fname)
        cmd = [
            ap.find_tool("ffmpeg") if ap else "ffmpeg", "-y",
            "-ss", str(ts),
            "-i", video,
            "-frames:v", "1",
            "-q:v", "2",
            "-loglevel", "error",
            out_jpg,
        ]
        subprocess.run(cmd, check=True)
        rel_path = os.path.join("frames", "audit", fname).replace("\\", "/")
        print(f"[AUDIT FRAME] Extracted {rel_path} (t={ts}s)", flush=True)
        return {
            "timestamp": ts,
            "filename": fname,
            "rel_path": rel_path,
            "sha256": sha256_file(out_jpg),
        }

    with ThreadPoolExecutor(max_workers=min(4, max(1, len(tasks)))) as ex:
        manifest_items = list(ex.map(_extract_one, tasks))

    cs_meta = build_contact_sheet(
        manifest_items,
        ws,
        os.path.join(out_dir, "audit_contact_sheet.jpg"),
        title="AICN Stage 1 Visual Audit Contact Sheet",
        cols=4,
    )
    if cs_meta is not None:
        print(
            f"[CONTACT SHEET] {cs_meta['rel_path']} ({cs_meta['rows']}x{cs_meta['cols']}, "
            f"{cs_meta['width']}x{cs_meta['height']})",
            flush=True,
        )

    manifest_path = os.path.join(ws, "data", "01_extracted_audit_manifest.json")
    payload = {"num_frames": len(manifest_items), "frames": manifest_items}
    if cs_meta is not None:
        payload["contact_sheet"] = cs_meta
    if ap is not None and hasattr(ap, "atomic_write_json"):
        ap.atomic_write_json(manifest_path, payload)
    else:
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    print(f"[DONE] Saved audit frame manifest ({len(manifest_items)} frames) to {manifest_path}", flush=True)
    print("[NEXT] Inspect frames/audit/audit_contact_sheet.jpg (or individual frames) using `read_file`, log visual context/names/homophones in 01_visual_audit_notes.md, then run verify_stage_1.py.", flush=True)


if __name__ == "__main__":
    main()
