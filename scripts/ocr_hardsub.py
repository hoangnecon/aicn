#!/usr/bin/env python3
"""
ocr_hardsub.py - Hardcoded Chinese Subtitle Extraction (v3.4.0).

Bottom-45% ROI calibration v1.1 with static disclaimer/watermark auto-exclusion,
hub-level ROI persistence, NVDEC/CPU crop+downscale decode, stroke-outline mask
differencing, CPU-capped parallel RapidOCR, progressive/bouncing subtitle
micro-chunk coalescing, and pure content-SHA-256 caching via aicn_platform.py.
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import os
import re
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import aicn_platform as ap  # noqa: E402

try:
    import av
except ImportError:  # pragma: no cover
    av = None  # type: ignore[assignment]

try:
    from rapidocr_onnxruntime import RapidOCR
except ImportError:  # pragma: no cover
    RapidOCR = None  # type: ignore[assignment,misc]


OCR_PIPELINE_VERSION = getattr(ap, "OCR_PIPELINE_VERSION", "ocr-1.1")
DEFAULT_SAMPLE_FPS = 3.0
DEFAULT_MAX_WORKERS = 4
DEFAULT_INTRA_THREADS = 2

STATIC_DISCLAIMER_PATTERNS: tuple[str, ...] = (
    "影视效果",
    "内容虚构",
    "无不良导向",
    "不良导向",
    "纯属虚构",
    "切勿模仿",
    "请勿模仿",
    "仅供娱乐",
    "理性观看",
    "请理性观看",
    "如有雷同",
    "纯属巧合",
    "剧情虚构",
    "戏剧效果",
    "演绎效果",
    "本剧纯属虚构",
    "故事纯属虚构",
    "本故事纯属虚构",
    "节目效果",
)

_CANONICAL_DISCLAIMER_COMPOSITES: tuple[str, ...] = (
    "影视效果内容虚构无不良导向",
    "影视效果内容虚构",
    "内容虚构无不良导向",
    "影视效果无不良导向",
    "本剧纯属虚构切勿模仿",
    "本剧纯属虚构请勿模仿",
    "本故事纯属虚构如有雷同纯属巧合",
    "故事纯属虚构如有雷同纯属巧合",
    "剧情虚构仅供娱乐理性观看",
    "戏剧效果仅供娱乐请理性观看",
    "演绎效果切勿模仿",
)

_CJK_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]+")
_STROKE_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))


def clean_zh(text: str) -> str:
    """Keep only CJK ideographs and ASCII alphanumeric characters."""
    return "".join(_CJK_RE.findall(text or ""))


def is_static_disclaimer_text(text: str) -> bool:
    """Return True when text contains a canonical disclaimer phrase or fuzzy-matches one."""
    cjk = clean_zh(text)
    if not cjk:
        return False
    for pat in STATIC_DISCLAIMER_PATTERNS:
        if pat in cjk:
            return True
    if len(cjk) >= 6:
        for comp in _CANONICAL_DISCLAIMER_COMPOSITES:
            if difflib.SequenceMatcher(None, cjk, comp).ratio() >= 0.72:
                return True
    return False


def strip_static_disclaimer_text(
    text: str,
    extra_static_texts: list[str] | None = None,
) -> str:
    """Strip static disclaimer/watermark substrings while preserving real dialogue."""
    if not text or not clean_zh(text):
        return ""

    orig = str(text)
    out = orig
    modified = False

    extra_clean: list[str] = []
    for ex in extra_static_texts or []:
        ec = clean_zh(ex)
        if len(ec) >= 4 and ec not in extra_clean:
            extra_clean.append(ec)

    # Sort longest-first so composite phrases strip cleanly before shorter sub-phrases.
    strip_targets = sorted(
        set(list(STATIC_DISCLAIMER_PATTERNS) + extra_clean),
        key=len,
        reverse=True,
    )
    for target in strip_targets:
        if len(target) < 4:
            continue
        pat = r"\s*".join(re.escape(ch) for ch in target)
        new_out, n_sub = re.subn(pat, "", out)
        if n_sub > 0:
            out = new_out
            modified = True

    rem_cjk = clean_zh(out)
    if not rem_cjk:
        return ""

    # Full-span fuzzy rejection against canonical composites and excluded static bands.
    fuzzy_pool: list[str] = list(_CANONICAL_DISCLAIMER_COMPOSITES) + extra_clean
    if modified:
        fuzzy_pool.extend(p for p in STATIC_DISCLAIMER_PATTERNS if len(p) >= 4)
    for ref in fuzzy_pool:
        if difflib.SequenceMatcher(None, rem_cjk, ref).ratio() >= 0.72:
            return ""

    if not modified:
        return orig.strip()

    out = out.strip(" \t\r\n,，;；:：、·•-—|/\\()（）[]【】")
    out = out.lstrip(".。!！?？")
    out = re.sub(r"\s{2,}", " ", out).strip()
    return out if clean_zh(out) else ""


def _get_ort_providers() -> list[str]:
    try:
        import onnxruntime as ort
        return list(ort.get_available_providers())
    except Exception:
        return []


def resolve_ocr_device(
    requested: str = "auto",
    available_providers: list[str] | None = None,
) -> str:
    """Resolve RapidOCR execution device ('cpu' or 'cuda').

    'auto' stays on 'cpu' unless AICN_OCR_DEVICE=cuda is explicitly set AND
    CUDAExecutionProvider is available, keeping GPU VRAM free for concurrent
    Demucs/Whisper workloads.
    """
    req = (requested or "auto").strip().lower()
    if req == "cpu":
        return "cpu"

    providers = available_providers if available_providers is not None else _get_ort_providers()
    has_cuda = "CUDAExecutionProvider" in providers

    if req == "cuda":
        if has_cuda:
            return "cuda"
        warnings.warn(
            "Requested OCR device 'cuda' but CUDAExecutionProvider is unavailable; falling back to 'cpu'.",
            RuntimeWarning,
            stacklevel=2,
        )
        return "cpu"

    env_dev = os.environ.get("AICN_OCR_DEVICE", "").strip().lower()
    if env_dev == "cuda" and has_cuda:
        return "cuda"
    return "cpu"


def build_rapidocr(
    ocr_device: str = "auto",
    intra_threads: int = DEFAULT_INTRA_THREADS,
    inter_threads: int = 1,
) -> Any:
    """Construct a RapidOCR instance with fixed max-side 640 limits and thread caps."""
    if RapidOCR is None:
        raise RuntimeError("rapidocr_onnxruntime is not installed")

    kwargs: dict[str, Any] = {
        "det_limit_type": "max",
        "det_limit_side_len": 640,
        "use_cls": False,
        "width_height_ratio": -1,
        "intra_op_num_threads": int(intra_threads),
        "inter_op_num_threads": int(inter_threads),
    }
    device = resolve_ocr_device(ocr_device)
    if device == "cuda":
        ap.register_cuda_dll_dirs()
        try:
            return RapidOCR(**kwargs, det_use_cuda=True, rec_use_cuda=True)
        except Exception as exc:
            warnings.warn(
                f"RapidOCR CUDA init failed ({exc}); falling back to CPU.",
                RuntimeWarning,
                stacklevel=2,
            )
    return RapidOCR(**kwargs)


def ocr_cache_key(
    src_sha: str,
    sample_fps: float = DEFAULT_SAMPLE_FPS,
    ocr_version: str = OCR_PIPELINE_VERSION,
    extra: dict[str, Any] | None = None,
) -> str:
    """Pure content-SHA-256 cache key (zero path dependence)."""
    payload: dict[str, Any] = {
        "v": ocr_version,
        "src": src_sha,
        "fps": round(float(sample_fps), 3),
        **(extra or {}),
    }
    return ap.hash_obj(payload)[:24]


def probe_video_dims(video_path: str | Path) -> tuple[int, int, float]:
    """Return (width, height, duration_s) using PyAV primary with ffprobe fallback."""
    vp = str(video_path)
    if av is not None:
        try:
            with av.open(vp) as container:
                vs = container.streams.video[0]
                dur = 0.0
                if container.duration:
                    dur = float(container.duration) / av.time_base
                elif vs.duration is not None and vs.time_base is not None:
                    dur = float(vs.duration * vs.time_base)
                w, h = int(vs.width), int(vs.height)
                if w > 0 and h > 0 and dur > 0.0:
                    return w, h, dur
        except Exception:
            pass

    ffprobe = ap.find_tool("ffprobe")
    cmd = [
        ffprobe,
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,duration",
        "-show_entries", "format=duration",
        "-of", "json",
        vp,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=15)
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {vp}: {res.stderr.strip()}")
    data = json.loads(res.stdout or "{}")
    streams = data.get("streams") or []
    if not streams:
        raise RuntimeError(f"No video stream found in {vp}")
    st = streams[0]
    w = int(st["width"])
    h = int(st["height"])
    raw_dur = st.get("duration") or (data.get("format") or {}).get("duration") or 0.0
    dur = float(raw_dur)
    if w <= 0 or h <= 0:
        raise RuntimeError(f"Invalid video dimensions {w}x{h} for {vp}")
    return w, h, dur


def _sample_bottom_frames_pyav(
    video_path: str,
    w: int,
    h: int,
    dur: float,
    y_scan0: int,
    scale: float,
    n_samples: int,
) -> list[np.ndarray]:
    if av is None:
        raise RuntimeError("PyAV is unavailable")
    frames: list[np.ndarray] = []
    with av.open(video_path) as container:
        vs = container.streams.video[0]
        vs.thread_type = "AUTO"
        tb = float(vs.time_base)
        for i in range(n_samples):
            ts = (dur * (i + 0.5) / n_samples) if dur > 0 else 0.0
            if tb > 0:
                container.seek(int(ts / tb), stream=vs, backward=True, any_frame=False)
            frame = None
            for f in container.decode(video=0):
                frame = f
                if f.pts is not None and f.pts * tb >= ts - 0.15:
                    break
            if frame is None:
                continue
            bgr = frame.to_ndarray(format="bgr24")[y_scan0:, :]
            if scale < 1.0:
                out_w = max(2, int(w * scale))
                out_h = max(2, int(bgr.shape[0] * scale))
                bgr = cv2.resize(bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
            frames.append(bgr)
    return frames


def _sample_bottom_frames_ffmpeg(
    video_path: str,
    w: int,
    h: int,
    dur: float,
    y_scan0: int,
    scale: float,
    n_samples: int,
) -> list[np.ndarray]:
    ff = ap.find_tool("ffmpeg")
    crop_h = max(2, int(h - y_scan0))
    out_w = max(2, int(w * scale)) if scale < 1.0 else int(w)
    out_h = max(2, int(crop_h * scale)) if scale < 1.0 else crop_h
    vf = f"crop={int(w)}:{crop_h}:0:{int(y_scan0)}"
    if scale < 1.0:
        vf += f",scale={out_w}:{out_h}"
    frame_bytes = out_w * out_h * 3
    frames: list[np.ndarray] = []
    for i in range(n_samples):
        ts = (dur * (i + 0.5) / n_samples) if dur > 0 else 0.0
        cmd = [
            ff, "-v", "error",
            "-ss", f"{ts:.3f}",
            "-i", video_path,
            "-frames:v", "1",
            "-vf", vf,
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "pipe:1",
        ]
        res = subprocess.run(cmd, capture_output=True, timeout=15)
        if res.returncode == 0 and len(res.stdout) >= frame_bytes:
            arr = np.frombuffer(res.stdout[:frame_bytes], dtype=np.uint8).reshape((out_h, out_w, 3)).copy()
            frames.append(arr)
    return frames


def _normalize_detection(d: dict[str, Any]) -> dict[str, Any]:
    out = dict(d)
    txt = str(out.get("text", "")).strip()
    out["text"] = txt
    out["clean"] = str(out.get("clean") or clean_zh(txt))
    y0 = float(out["y0"])
    y1 = float(out["y1"])
    out["y0"] = y0
    out["y1"] = y1
    out["x0"] = float(out.get("x0", 0.0))
    out["x1"] = float(out.get("x1", 0.0))
    out["yc"] = float(out.get("yc", 0.5 * (y0 + y1)))
    out["h"] = float(out.get("h", max(1.0, y1 - y0)))
    out["cx"] = float(out.get("cx", 0.5))
    out["score"] = float(out.get("score", 0.0))
    out["frame_idx"] = int(out.get("frame_idx", 0))
    return out


def _texts_match_static(c1: str, c2: str, fuzzy_thresh: float = 0.70) -> bool:
    if not c1 or not c2:
        return False
    if c1 == c2:
        return True
    short, long = (c1, c2) if len(c1) <= len(c2) else (c2, c1)
    if len(short) >= 3 and short in long:
        return True
    return difflib.SequenceMatcher(None, c1, c2).ratio() >= fuzzy_thresh


def classify_static_and_dynamic_boxes(
    detections: list[dict[str, Any]],
    n_frames: int,
    y_tol: float = 24.0,
    fuzzy_thresh: float = 0.70,
    min_frame_ratio: float = 0.40,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate static disclaimer/watermark Y-bands from dynamic dialogue boxes."""
    if not detections:
        return [], [], []

    normed = [_normalize_detection(d) for d in detections]
    normed.sort(key=lambda d: (d["yc"], d["frame_idx"], d["x0"]))

    # Anchor-median Y-band clustering (prevents runaway single-linkage chaining).
    y_bands: list[list[dict[str, Any]]] = []
    band_anchors: list[float] = []
    for d in normed:
        if y_bands and abs(d["yc"] - band_anchors[-1]) <= y_tol:
            y_bands[-1].append(d)
            band_anchors[-1] = float(np.median([x["yc"] for x in y_bands[-1]]))
        else:
            y_bands.append([d])
            band_anchors.append(d["yc"])

    n_eff = max(1, int(n_frames))
    req_frames = 2 if n_eff < 3 else max(3, math.ceil(min_frame_ratio * n_eff))

    candidate_dynamic: list[dict[str, Any]] = []
    static_boxes: list[dict[str, Any]] = []
    static_excluded_bands: list[dict[str, Any]] = []

    for band in y_bands:
        by_frame: dict[int, list[dict[str, Any]]] = {}
        for b in band:
            by_frame.setdefault(b["frame_idx"], []).append(b)

        frame_entries: list[tuple[int, str, str, list[dict[str, Any]]]] = []
        disclaimer_frames = 0
        for fidx in sorted(by_frame):
            f_boxes = sorted(by_frame[fidx], key=lambda x: x["x0"])
            f_text = " ".join(x["text"] for x in f_boxes if x["text"]).strip()
            f_clean = "".join(x["clean"] for x in f_boxes if x["clean"])
            if is_static_disclaimer_text(f_text) or any(is_static_disclaimer_text(x["text"]) for x in f_boxes):
                disclaimer_frames += 1
            frame_entries.append((fidx, f_text, f_clean, f_boxes))

        distinct_frames = len(frame_entries)
        is_canon_band = disclaimer_frames > 0 and (
            disclaimer_frames == distinct_frames or disclaimer_frames >= max(1, distinct_frames // 2)
        )

        # Check static persistence across distinct frames (handles RapidOCR split boxes).
        anchors: list[str] = []
        for _, _, fc, f_boxes in frame_entries:
            if len(fc) >= 2 and fc not in anchors:
                anchors.append(fc)
            for bx in f_boxes:
                if len(bx["clean"]) >= 3 and bx["clean"] not in anchors:
                    anchors.append(bx["clean"])

        best_match_frames = 0
        best_anchor = ""
        for anc in anchors:
            matched_f = 0
            for _, _, fc, f_boxes in frame_entries:
                if _texts_match_static(fc, anc, fuzzy_thresh) or any(
                    _texts_match_static(bx["clean"], anc, fuzzy_thresh) for bx in f_boxes
                ):
                    matched_f += 1
            if matched_f > best_match_frames or (matched_f == best_match_frames and len(anc) > len(best_anchor)):
                best_match_frames = matched_f
                best_anchor = anc

        is_persistent_band = best_match_frames >= req_frames

        if is_canon_band or is_persistent_band:
            reasons: list[str] = []
            if is_canon_band:
                reasons.append("canonical_disclaimer")
            if is_persistent_band:
                reasons.append("static_persistence")

            rep_texts = [ft for _, ft, _, _ in frame_entries if ft]
            rep_text = max(rep_texts, key=len) if rep_texts else best_anchor
            static_boxes.extend(band)
            static_excluded_bands.append({
                "y0": round(float(min(b["y0"] for b in band)), 1),
                "y1": round(float(max(b["y1"] for b in band)), 1),
                "yc": round(float(np.median([b["yc"] for b in band])), 1),
                "x0": round(float(min(b["x0"] for b in band)), 1),
                "x1": round(float(max(b["x1"] for b in band)), 1),
                "cx": round(float(np.median([b["cx"] for b in band])), 3),
                "text": rep_text,
                "frames": int(distinct_frames),
                "ratio": round(float(distinct_frames) / float(n_eff), 3),
                "reason": "+".join(reasons),
            })
        else:
            for b in band:
                if is_static_disclaimer_text(b["text"]):
                    static_boxes.append(b)
                else:
                    candidate_dynamic.append(b)

    # Sweep any degraded/residual detections whose yc falls within +/-6px of an excluded band.
    dynamic_boxes: list[dict[str, Any]] = []
    for b in candidate_dynamic:
        if any((sb["y0"] - 6.0) <= b["yc"] <= (sb["y1"] + 6.0) for sb in static_excluded_bands):
            static_boxes.append(b)
        else:
            dynamic_boxes.append(b)

    return dynamic_boxes, static_boxes, static_excluded_bands


def _round_even_in_bounds(
    y0: int,
    y1: int,
    min_y0: int,
    max_y1: int,
    max_cap_h: int,
) -> tuple[int, int]:
    """Adjust [y0, y1] so height is even, <= max_cap_h, and strictly within [min_y0, max_y1]."""
    y0 = max(min_y0, y0)
    y1 = min(max_y1, y1)
    if y1 - y0 < 2:
        if y0 + 2 <= max_y1:
            y1 = y0 + 2
        elif y1 - 2 >= min_y0:
            y0 = y1 - 2
    rh = y1 - y0
    if rh > max_cap_h and max_cap_h >= 2:
        rh = max_cap_h
        y1 = min(max_y1, y0 + rh)
        y0 = max(min_y0, y1 - rh)
        rh = y1 - y0
    if rh % 2 == 1:
        if rh + 1 <= max_cap_h:
            if y1 + 1 <= max_y1:
                y1 += 1
            elif y0 - 1 >= min_y0:
                y0 -= 1
            else:
                y1 = max(y0 + 2, y1 - 1)
        else:
            y1 = max(y0 + 2, y1 - 1)
    return int(y0), int(max(2, y1 - y0))


def select_dialogue_band(
    dynamic_boxes: list[dict[str, Any]],
    static_excluded_bands: list[dict[str, Any]],
    h: int,
    n_samples: int = 24,
) -> dict[str, Any]:
    """Cluster dynamic centered detections, select winning dialogue band, and clip clear of static bands."""
    n_samples = max(1, int(n_samples))
    centered = [
        _normalize_detection(b)
        for b in dynamic_boxes
        if 0.18 <= float(b.get("cx", 0.5)) <= 0.82
        and float(b.get("score", 0.0)) >= 0.70
        and len(clean_zh(str(b.get("text", "")))) >= 2
        and not is_static_disclaimer_text(str(b.get("text", "")))
    ]
    if not centered:
        return {
            "has_hardsub": False,
            "hits": 0,
            "samples": n_samples,
            "roi_y0": None,
            "roi_h": None,
            "med_text_h": 0.0,
            "static_excluded_bands": list(static_excluded_bands),
            "unique_dynamic_texts": 0,
        }

    centered.sort(key=lambda b: (b["yc"], b["frame_idx"], b["x0"]))
    global_med_h = float(np.median([b["h"] for b in centered]))
    tol = max(36.0, 1.15 * global_med_h)

    clusters: list[list[dict[str, Any]]] = []
    anchors: list[float] = []
    for b in centered:
        if clusters and abs(b["yc"] - anchors[-1]) <= tol:
            clusters[-1].append(b)
            anchors[-1] = float(np.median([x["yc"] for x in clusters[-1]]))
        else:
            clusters.append([b])
            anchors.append(b["yc"])

    def _cluster_score(cl: list[dict[str, Any]]) -> tuple[int, int]:
        by_f: dict[int, list[dict[str, Any]]] = {}
        for item in cl:
            by_f.setdefault(item["frame_idx"], []).append(item)
        uniq = {
            "".join(x["clean"] for x in sorted(fb, key=lambda k: k["x0"]))
            for fb in by_f.values()
        }
        uniq.discard("")
        return len(uniq), len(by_f)

    win_cluster = max(clusters, key=_cluster_score)
    unique_texts, hits = _cluster_score(win_cluster)

    min_hits = min(6, max(2, n_samples // 4))
    req_unique = 2 if hits >= 3 else 1
    has_hardsub = bool(hits >= min_hits and unique_texts >= req_unique)

    if not has_hardsub:
        return {
            "has_hardsub": False,
            "hits": int(hits),
            "samples": n_samples,
            "roi_y0": None,
            "roi_h": None,
            "med_text_h": round(float(np.median([b["h"] for b in win_cluster])), 1),
            "static_excluded_bands": list(static_excluded_bands),
            "unique_dynamic_texts": int(unique_texts),
        }

    # Include same-frame centered companion 2nd-line boxes within 1.45 * med_h of winning cluster yc.
    win_med_h = float(np.median([b["h"] for b in win_cluster]))
    win_yc = float(np.median([b["yc"] for b in win_cluster]))
    win_frames = {b["frame_idx"] for b in win_cluster}
    companion_tol = max(tol, 1.45 * win_med_h)

    selected: list[dict[str, Any]] = list(win_cluster)
    selected_ids = {id(b) for b in selected}
    for b in centered:
        if id(b) in selected_ids:
            continue
        if b["frame_idx"] in win_frames and abs(b["yc"] - win_yc) <= companion_tol:
            if not any((sb["y0"] - 6.0) <= b["yc"] <= (sb["y1"] + 6.0) for sb in static_excluded_bands):
                selected.append(b)
                selected_ids.add(id(b))

    med_h = float(np.median([b["h"] for b in selected]))
    dialogue_yc = float(np.median([b["yc"] for b in selected]))

    min_allowed_y0 = 0
    max_allowed_y1 = int(h)
    for sb in static_excluded_bands:
        if float(sb["yc"]) < dialogue_yc:
            min_allowed_y0 = max(min_allowed_y0, int(math.ceil(float(sb["y1"]) + 6.0)))
        elif float(sb["yc"]) > dialogue_yc:
            max_allowed_y1 = min(max_allowed_y1, int(math.floor(float(sb["y0"]) - 6.0)))

    if max_allowed_y1 - min_allowed_y0 < 2:
        min_allowed_y0 = 0
        max_allowed_y1 = int(h)

    pad = 0.55 * med_h
    raw_y0 = int(math.floor(float(np.percentile([b["y0"] for b in selected], 5)) - pad))
    raw_y1 = int(math.ceil(float(np.percentile([b["y1"] for b in selected], 95)) + pad))

    roi_y0 = max(min_allowed_y0, raw_y0)
    roi_y1 = min(max_allowed_y1, raw_y1)
    if roi_y1 <= roi_y0:
        roi_y0 = max(min_allowed_y0, int(round(dialogue_yc - pad)))
        roi_y1 = min(max_allowed_y1, int(round(dialogue_yc + pad)))

    max_cap_h = min(max(120, int(3.8 * med_h)), int(0.24 * h)) if h >= 64 else int(h)
    max_cap_h = max(2, min(max_cap_h, max_allowed_y1 - min_allowed_y0))

    if (roi_y1 - roi_y0) > max_cap_h:
        cy = dialogue_yc
        roi_y0 = int(round(cy - 0.5 * max_cap_h))
        roi_y1 = roi_y0 + max_cap_h
        if roi_y0 < min_allowed_y0:
            roi_y0 = min_allowed_y0
            roi_y1 = min(max_allowed_y1, roi_y0 + max_cap_h)
        if roi_y1 > max_allowed_y1:
            roi_y1 = max_allowed_y1
            roi_y0 = max(min_allowed_y0, roi_y1 - max_cap_h)

    if (roi_y1 - roi_y0) < 64 and (max_allowed_y1 - min_allowed_y0) >= 64 and max_cap_h >= 64:
        mid = 0.5 * (roi_y0 + roi_y1)
        roi_y0 = int(round(mid - 32))
        roi_y1 = roi_y0 + 64
        if roi_y0 < min_allowed_y0:
            roi_y0 = min_allowed_y0
            roi_y1 = min(max_allowed_y1, roi_y0 + 64)
        if roi_y1 > max_allowed_y1:
            roi_y1 = max_allowed_y1
            roi_y0 = max(min_allowed_y0, roi_y1 - 64)

    roi_y0, roi_h = _round_even_in_bounds(roi_y0, roi_y1, min_allowed_y0, max_allowed_y1, max_cap_h)
    return {
        "has_hardsub": True,
        "hits": int(hits),
        "samples": n_samples,
        "roi_y0": int(roi_y0),
        "roi_h": int(roi_h),
        "med_text_h": round(med_h, 1),
        "static_excluded_bands": list(static_excluded_bands),
        "unique_dynamic_texts": int(unique_texts),
    }


def _sample_full_frames_for_proof(
    video_path: str,
    w: int,
    h: int,
    dur: float,
    n_proof: int = 4,
) -> list[tuple[float, np.ndarray]]:
    """Decode up to 4 evenly spaced full BGR frames for visual ROI calibration proof."""
    timestamps = [
        (dur * (i + 0.5) / n_proof) if dur > 0 else 0.0
        for i in range(n_proof)
    ]
    out: list[tuple[float, np.ndarray]] = []
    if av is not None:
        try:
            with av.open(video_path) as container:
                vs = container.streams.video[0]
                vs.thread_type = "AUTO"
                tb = float(vs.time_base)
                for ts in timestamps:
                    if tb > 0:
                        container.seek(int(ts / tb), stream=vs, backward=True, any_frame=False)
                    frame = None
                    for f in container.decode(video=0):
                        frame = f
                        if f.pts is not None and f.pts * tb >= ts - 0.15:
                            break
                    if frame is not None:
                        out.append((ts, frame.to_ndarray(format="bgr24")))
            if out:
                return out
        except Exception:
            out = []

    ff = ap.find_tool("ffmpeg")
    frame_bytes = int(w) * int(h) * 3
    if frame_bytes <= 0:
        return []
    for ts in timestamps:
        cmd = [
            ff, "-v", "error",
            "-ss", f"{ts:.3f}",
            "-i", video_path,
            "-frames:v", "1",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "pipe:1",
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, timeout=15)
            if res.returncode == 0 and len(res.stdout) >= frame_bytes:
                arr = np.frombuffer(res.stdout[:frame_bytes], dtype=np.uint8).reshape((int(h), int(w), 3)).copy()
                out.append((ts, arr))
        except Exception:
            continue
    return out


def render_roi_calibration_proof(
    video_path: str | Path,
    w: int,
    h: int,
    dur: float,
    roi: dict[str, Any],
    output_path: str | Path,
    sample_frames: list[tuple[float, np.ndarray]] | None = None,
) -> str | None:
    """Render a 2x2 visual calibration proof JPEG (GREEN=dialogue ROI, RED=excluded static bands)."""
    frames = list(sample_frames or [])
    if not frames:
        frames = _sample_full_frames_for_proof(str(video_path), w, h, dur, n_proof=4)
    if not frames:
        return None

    while len(frames) < 4:
        frames.append(frames[-1])
    frames = frames[:4]

    panel_w = min(480, max(160, int(w)))
    panel_h = max(120, int(round(float(h) * (panel_w / max(1.0, float(w))))))
    sx = panel_w / max(1.0, float(w))
    sy = panel_h / max(1.0, float(h))

    y_scan0 = int(roi.get("y_scan0") if roi.get("y_scan0") is not None else int(h * 0.55))
    roi_y0 = roi.get("roi_y0")
    roi_h = roi.get("roi_h")
    static_bands = roi.get("static_excluded_bands") or []

    panels: list[np.ndarray] = []
    for ts, raw_bgr in frames:
        p = cv2.resize(raw_bgr, (panel_w, panel_h), interpolation=cv2.INTER_AREA)

        # Scan top boundary guide line (yellow-cyan)
        ys_px = max(0, min(panel_h - 1, int(round(y_scan0 * sy))))
        cv2.line(p, (0, ys_px), (panel_w - 1, ys_px), (255, 210, 0), 1)
        cv2.putText(p, f"y_scan0={y_scan0}", (8, max(14, ys_px - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 210, 0), 1, cv2.LINE_AA)

        # Excluded static disclaimer/watermark bands (RED)
        for idx, sb in enumerate(static_bands):
            sy0 = max(0, min(panel_h - 1, int(round(float(sb["y0"]) * sy))))
            sy1 = max(sy0 + 2, min(panel_h - 1, int(round(float(sb["y1"]) * sy))))
            cv2.rectangle(p, (2, sy0), (panel_w - 3, sy1), (0, 0, 255), 2)
            cv2.putText(
                p,
                f"STATIC #{idx + 1} ({sb.get('frames', '?')}f)",
                (8, max(14, sy0 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )

        # Locked dialogue ROI (GREEN)
        if roi_y0 is not None and roi_h is not None:
            ry0 = max(0, min(panel_h - 1, int(round(float(roi_y0) * sy))))
            ry1 = max(ry0 + 2, min(panel_h - 1, int(round((float(roi_y0) + float(roi_h)) * sy))))
            cv2.rectangle(p, (2, ry0), (panel_w - 3, ry1), (0, 230, 0), 2)
            cv2.putText(
                p,
                f"DIALOGUE ROI y0={roi_y0} h={roi_h}",
                (8, max(14, ry0 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (0, 230, 0),
                1,
                cv2.LINE_AA,
            )

        cv2.rectangle(p, (6, 6), (92, 28), (15, 15, 15), -1)
        cv2.putText(p, f"t={ts:.1f}s", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(p)

    top_row = np.hstack([panels[0], panels[1]])
    bot_row = np.hstack([panels[2], panels[3]])
    grid = np.vstack([top_row, bot_row])

    header_h = 54
    header = np.full((header_h, grid.shape[1], 3), (24, 24, 28), dtype=np.uint8)
    src_tag = roi.get("source", "auto")
    if roi.get("reused_from_hub"):
        src_tag = f"{src_tag}(hub-reused)"
    title = (
        f"AICN ROI Calibration {OCR_PIPELINE_VERSION} | {w}x{h} | "
        f"source={src_tag} | has_hardsub={bool(roi.get('has_hardsub'))} | "
        f"roi=({roi_y0}, {roi_h}) | static_excluded={len(static_bands)}"
    )
    cv2.putText(header, title, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 240, 240), 1, cv2.LINE_AA)
    canvas = np.vstack([header, grid])

    target = os.path.abspath(str(output_path))
    os.makedirs(os.path.dirname(target), exist_ok=True)
    tmp = f"{target}.{os.getpid()}.tmp.jpg"
    try:
        ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            return None
        with open(tmp, "wb") as f:
            f.write(buf.tobytes())
        os.replace(tmp, target)
        return target
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def parse_roi_arg(raw: str | tuple[int, int] | list[int] | None) -> tuple[int, int] | None:
    """Parse --roi 'y0,h' into (y0, h) integer tuple."""
    if raw is None or raw == "":
        return None
    if isinstance(raw, (tuple, list)):
        if len(raw) != 2:
            raise ValueError(f"Expected 2 integers for ROI, got {raw!r}")
        y0, rh = int(raw[0]), int(raw[1])
    else:
        parts = [p.strip() for p in str(raw).split(",")]
        if len(parts) != 2:
            raise ValueError(f"Invalid --roi '{raw}'; expected 'y0,h' (e.g. 1280,156)")
        y0, rh = int(parts[0]), int(parts[1])
    if y0 < 0 or rh <= 0:
        raise ValueError(f"Invalid --roi ({y0}, {rh}): require y0 >= 0 and h > 0")
    return y0, rh


def resolve_hub_from_workspace(workspace: str | Path | None) -> Path | None:
    """Resolve the Series Hub root from a unit workspace path, if applicable."""
    if not workspace:
        return None
    ws = Path(os.path.abspath(str(workspace)))
    cfg_path = ws / "config" / "project_config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            cfg = {}
        if isinstance(cfg, dict):
            hub_rel = str(cfg.get("series_hub_rel") or "").strip()
            if hub_rel:
                cand = Path(os.path.abspath(str(ws / hub_rel)))
                if cand.is_dir() and ((cand / "units").is_dir() or (cand / "config").is_dir()):
                    return cand
            hub_abs = str(cfg.get("series_hub_dir") or "").strip()
            if hub_abs:
                cand = Path(os.path.abspath(hub_abs))
                if cand.is_dir() and ((cand / "units").is_dir() or (cand / "config").is_dir()):
                    return cand
    if ws.parent.name == "units" and ws.parent.parent.exists():
        return ws.parent.parent
    return None


def load_hub_subtitle_roi(hub: str | Path, w: int, h: int) -> dict[str, Any] | None:
    """Load hub-level calibrated subtitle ROI matching [w, h] and OCR_PIPELINE_VERSION."""
    hub_p = Path(os.path.abspath(str(hub)))
    roi_path = hub_p / "config" / "subtitle_roi.json"
    if not roi_path.is_file():
        return None
    lock_path = hub_p / "config" / ".subtitle_roi.lock"
    with ap.file_lock(lock_path, label="subtitle_roi"):
        try:
            data = json.loads(roi_path.read_text(encoding="utf-8"))
        except Exception:
            return None
    if not isinstance(data, dict):
        return None
    profiles = data.get("profiles") or {}
    entry = profiles.get(f"{int(w)}x{int(h)}")
    if not isinstance(entry, dict):
        return None
    if entry.get("dims") != [int(w), int(h)]:
        return None
    if entry.get("ocr_version") != OCR_PIPELINE_VERSION:
        return None
    ry0, rh = entry.get("roi_y0"), entry.get("roi_h")
    if ry0 is None or rh is None:
        return None
    ry0_i, rh_i = int(ry0), int(rh)
    if ry0_i < 0 or rh_i <= 0 or (ry0_i + rh_i) > int(h):
        return None
    return {
        "has_hardsub": True,
        "hits": int(entry.get("hits", 0)),
        "samples": int(entry.get("samples", 0)),
        "roi_y0": ry0_i,
        "roi_h": rh_i,
        "med_text_h": float(entry.get("med_text_h", 0.0)),
        "static_excluded_bands": list(entry.get("static_excluded_bands") or []),
        "unique_dynamic_texts": int(entry.get("unique_dynamic_texts", 0)),
        "y_scan0": int(entry.get("y_scan0", int(h * 0.55))),
        "elapsed_s": 0.0,
        "source": str(entry.get("source", "auto")),
        "reused_from_hub": True,
    }


def save_hub_subtitle_roi(
    hub: str | Path,
    w: int,
    h: int,
    roi: dict[str, Any],
    source: str = "auto",
    force: bool = False,
) -> bool:
    """Persist hub-level calibrated subtitle ROI (never overwriting 'manual' with 'auto' unless forced)."""
    if not roi.get("has_hardsub") and source != "manual":
        return False
    if roi.get("roi_y0") is None or roi.get("roi_h") is None:
        return False

    hub_p = Path(os.path.abspath(str(hub)))
    roi_path = hub_p / "config" / "subtitle_roi.json"
    lock_path = hub_p / "config" / ".subtitle_roi.lock"
    key = f"{int(w)}x{int(h)}"

    with ap.file_lock(lock_path, label="subtitle_roi"):
        data: dict[str, Any] = {"version": OCR_PIPELINE_VERSION, "profiles": {}}
        if roi_path.is_file():
            try:
                loaded = json.loads(roi_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data = loaded
            except Exception:
                pass
        profiles = data.setdefault("profiles", {})
        existing = profiles.get(key)
        if isinstance(existing, dict) and existing.get("source") == "manual" and source != "manual" and not force:
            return False

        data["version"] = OCR_PIPELINE_VERSION
        profiles[key] = {
            "dims": [int(w), int(h)],
            "ocr_version": OCR_PIPELINE_VERSION,
            "roi_y0": int(roi["roi_y0"]),
            "roi_h": int(roi["roi_h"]),
            "med_text_h": float(roi.get("med_text_h", 0.0)),
            "static_excluded_bands": list(roi.get("static_excluded_bands") or []),
            "hits": int(roi.get("hits", 0)),
            "samples": int(roi.get("samples", 0)),
            "unique_dynamic_texts": int(roi.get("unique_dynamic_texts", 0)),
            "y_scan0": int(roi.get("y_scan0", int(h * 0.55))),
            "source": source,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        ap.atomic_write_json(roi_path, data)
    return True


def detect_hardsub_roi(
    video_path: str | Path,
    w: int,
    h: int,
    dur: float,
    ocr: Any = None,
    n_samples: int = 24,
    ocr_device: str = "auto",
) -> dict[str, Any]:
    """Probe the bottom 45% of sampled frames, exclude static disclaimers, and lock dialogue ROI."""
    t0 = time.time()
    vp = str(video_path)
    n_samples = max(1, int(n_samples))
    y_scan0 = int(h * 0.55)
    scale = min(1.0, 960.0 / float(w)) if w > 0 else 1.0

    if ocr is None:
        ocr = build_rapidocr(ocr_device=ocr_device, intra_threads=DEFAULT_INTRA_THREADS, inter_threads=1)

    frames: list[np.ndarray] = []
    try:
        frames = _sample_bottom_frames_pyav(vp, w, h, dur, y_scan0, scale, n_samples)
    except Exception:
        frames = []

    if not frames:
        frames = _sample_bottom_frames_ffmpeg(vp, w, h, dur, y_scan0, scale, n_samples)

    detections: list[dict[str, Any]] = []
    for fidx, bgr_s in enumerate(frames):
        res, _ = ocr(bgr_s)
        if not res:
            continue
        for box, txt, score in res:
            sc_f = float(score)
            txt_s = str(txt).strip()
            cjk = clean_zh(txt_s)
            if sc_f < 0.65 or len(cjk) < 2:
                continue
            xs = [float(p[0]) / scale for p in box]
            ys = [y_scan0 + float(p[1]) / scale for p in box]
            x0, x1 = min(xs), max(xs)
            y0, y1 = min(ys), max(ys)
            cx = 0.5 * (x0 + x1) / max(1.0, float(w))
            yc = 0.5 * (y0 + y1)
            bh = max(1.0, y1 - y0)
            detections.append({
                "frame_idx": fidx,
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "cx": cx,
                "yc": yc,
                "h": bh,
                "text": txt_s,
                "clean": cjk,
                "score": sc_f,
            })

    n_seen = len(frames) if frames else n_samples
    dynamic_boxes, _static_boxes, static_excluded_bands = classify_static_and_dynamic_boxes(
        detections, n_frames=n_seen
    )
    roi = select_dialogue_band(
        dynamic_boxes, static_excluded_bands, h=int(h), n_samples=n_samples
    )
    roi["y_scan0"] = y_scan0
    roi["elapsed_s"] = round(time.time() - t0, 2)
    roi["source"] = "auto"
    roi["reused_from_hub"] = False
    return roi


def subtitle_stroke_mask(bgr: np.ndarray) -> np.ndarray:
    """Isolate bright low-chroma subtitle fill pixels bordered by a dark outline."""
    b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    bright = ((mn >= 190) & ((mx - mn) <= 65)).astype(np.uint8)
    dark = (mx <= 65).astype(np.uint8)
    near_dark = cv2.dilate(dark, _STROKE_KERNEL, iterations=1)
    return cv2.bitwise_and(bright, near_dark)


def mask_iou(m1: np.ndarray, m2: np.ndarray) -> float:
    """Compute intersection-over-union of two binary stroke masks."""
    inter = int(np.count_nonzero(cv2.bitwise_and(m1, m2)))
    union = int(np.count_nonzero(cv2.bitwise_or(m1, m2)))
    return (inter / union) if union > 0 else 1.0


def build_decode_cmd(
    video_path: str | Path,
    w: int,
    h: int,
    roi_y0: int,
    roi_h: int,
    out_w: int,
    out_h: int,
    sample_fps: float,
    hwaccel: str | None = None,
    ffmpeg_bin: str | None = None,
) -> list[str]:
    """Build the FFmpeg raw BGR24 ROI crop/downscale command."""
    ff = ffmpeg_bin or ap.find_tool("ffmpeg")
    cmd = [ff, "-v", "error"]
    if hwaccel:
        cmd += ["-hwaccel", str(hwaccel)]
    cmd += [
        "-i", str(video_path),
        "-vf", f"fps={sample_fps},crop={int(w)}:{int(roi_h)}:0:{int(roi_y0)},scale={int(out_w)}:{int(out_h)}",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "pipe:1",
    ]
    return cmd


def _should_try_cuda_hwaccel(ffmpeg_bin: str) -> bool:
    if ap.is_macos():
        return False
    try:
        if ap.detect_video_backend(ffmpeg_bin=ffmpeg_bin) == "nvenc":
            return True
    except Exception:
        pass
    try:
        return bool(ap._cached_gpu_info().get("cuda"))
    except Exception:
        return False


def _finalize_visual_run(cur_run: dict[str, Any]) -> dict[str, Any]:
    candidates = cur_run.pop("_candidates")
    mid_target = 0.5 * (cur_run["start_idx"] + cur_run["end_idx"])
    best_idx, best_img = min(candidates, key=lambda c: (abs(c[0] - mid_target), c[0]))
    cur_run["mid_idx"] = best_idx
    cur_run["mid_img"] = best_img
    return cur_run


def _decode_runs_once(
    cmd: list[str],
    out_w: int,
    out_h: int,
    min_pix: int,
    iou_thresh: float,
) -> tuple[list[dict[str, Any]], int, int, str]:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    assert proc.stderr is not None

    frame_bytes = out_w * out_h * 3
    runs: list[dict[str, Any]] = []
    cur_run: dict[str, Any] | None = None
    prev_mask: np.ndarray | None = None
    frame_idx = 0

    while True:
        buf = proc.stdout.read(frame_bytes)
        if len(buf) < frame_bytes:
            break
        img = np.frombuffer(buf, dtype=np.uint8).reshape((out_h, out_w, 3))
        mask = subtitle_stroke_mask(img)
        pix = int(np.count_nonzero(mask))

        if pix < min_pix:
            if cur_run is not None:
                runs.append(_finalize_visual_run(cur_run))
                cur_run = None
            prev_mask = None
        else:
            if cur_run is None or mask_iou(mask, prev_mask) < iou_thresh:  # type: ignore[arg-type]
                if cur_run is not None:
                    runs.append(_finalize_visual_run(cur_run))
                cur_run = {
                    "start_idx": frame_idx,
                    "end_idx": frame_idx,
                    "max_pix": pix,
                    "_candidates": [(frame_idx, img.copy())],
                }
            else:
                cur_run["end_idx"] = frame_idx
                if pix > cur_run["max_pix"]:
                    cur_run["max_pix"] = pix
                    cur_run["_candidates"] = [(frame_idx, img.copy())]
                elif pix == cur_run["max_pix"]:
                    cands = cur_run["_candidates"]
                    if len(cands) < 64:
                        cands.append((frame_idx, img.copy()))
                    else:
                        # Keep bounded memory while preserving spread across the run.
                        cands[-1] = (frame_idx, img.copy())
            prev_mask = mask
        frame_idx += 1

    if cur_run is not None:
        runs.append(_finalize_visual_run(cur_run))

    stderr_txt = proc.stderr.read().decode("utf-8", errors="replace").strip()
    proc.wait()
    return runs, frame_idx, int(proc.returncode or 0), stderr_txt


def extract_visual_runs(
    video_path: str | Path,
    w: int,
    h: int,
    roi_y0: int,
    roi_h: int,
    sample_fps: float = DEFAULT_SAMPLE_FPS,
    hwaccel: str = "auto",
    min_pix: int = 80,
    iou_thresh: float = 0.60,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Decode cropped ROI frames and group consecutive subtitle frames into visual runs."""
    t0 = time.time()
    ff = ap.find_tool("ffmpeg")
    out_w = min(960, int(w)) if int(w) > 0 else 960
    out_w = max(2, (out_w // 2) * 2)
    out_h = max(48, (int(round(roi_h * (out_w / max(1, int(w))))) // 2) * 2)

    req_hw = (hwaccel or "auto").strip().lower()
    use_cuda = False
    if req_hw == "cuda":
        use_cuda = True
    elif req_hw == "auto":
        use_cuda = _should_try_cuda_hwaccel(ff)

    hwaccel_used = "cpu"
    hwaccel_fallback = False

    if use_cuda:
        cuda_cmd = build_decode_cmd(
            video_path, w, h, roi_y0, roi_h, out_w, out_h, sample_fps, hwaccel="cuda", ffmpeg_bin=ff
        )
        runs, frame_idx, rc, err = _decode_runs_once(cuda_cmd, out_w, out_h, min_pix, iou_thresh)
        if rc == 0 and frame_idx > 0:
            hwaccel_used = "cuda"
        else:
            hwaccel_fallback = True
            warnings.warn(
                f"FFmpeg -hwaccel cuda decode failed (rc={rc}, frames={frame_idx}: {err}); retrying on CPU.",
                RuntimeWarning,
                stacklevel=2,
            )
            cpu_cmd = build_decode_cmd(
                video_path, w, h, roi_y0, roi_h, out_w, out_h, sample_fps, hwaccel=None, ffmpeg_bin=ff
            )
            runs, frame_idx, rc, err = _decode_runs_once(cpu_cmd, out_w, out_h, min_pix, iou_thresh)
            if rc != 0:
                raise RuntimeError(f"ffmpeg decode exited rc={rc}: {err}")
    else:
        cpu_cmd = build_decode_cmd(
            video_path, w, h, roi_y0, roi_h, out_w, out_h, sample_fps, hwaccel=None, ffmpeg_bin=ff
        )
        runs, frame_idx, rc, err = _decode_runs_once(cpu_cmd, out_w, out_h, min_pix, iou_thresh)
        if rc != 0:
            raise RuntimeError(f"ffmpeg decode exited rc={rc}: {err}")

    t_dec = time.time() - t0
    stats = {
        "sample_fps": float(sample_fps),
        "crop_size": f"{out_w}x{out_h}",
        "total_frames_sampled": frame_idx,
        "visual_runs_before_ocr": len(runs),
        "hwaccel_used": hwaccel_used,
        "hwaccel_fallback": hwaccel_fallback,
        "decode_and_diff_s": round(t_dec, 2),
    }
    return runs, stats


def coalesce_ocr_spans(
    raw_spans: list[dict[str, Any]],
    merge_gap_s: float = 0.45,
    sim_thresh: float = 0.82,
) -> list[dict[str, Any]]:
    """Coalesce duplicate, progressively-revealed, and trailing bounce subtitle spans."""
    merged: list[dict[str, Any]] = []
    for s in raw_spans:
        txt = str(s.get("text", "")).strip()
        cjk = clean_zh(txt)
        if not cjk:
            continue
        st = round(float(s["start"]), 3)
        et = round(float(s["end"]), 3)
        sc = round(float(s.get("score", 0.0)), 3)

        if merged:
            prev = merged[-1]
            gap = st - prev["end"]
            prev_cjk = clean_zh(prev["text"])
            prev_dur = prev["end"] - prev["start"]
            cur_dur = et - st

            if gap <= merge_gap_s:
                sim = difflib.SequenceMatcher(None, prev_cjk, cjk).ratio()
                if prev_cjk == cjk or sim >= sim_thresh:
                    prev["end"] = max(prev["end"], et)
                    if sc > prev["score"] or len(cjk) > len(prev_cjk):
                        prev["text"] = txt
                        prev["score"] = sc
                    continue

                if (
                    len(prev_cjk) >= 1
                    and prev_cjk in cjk
                    and len(cjk) > len(prev_cjk)
                    and (prev_dur <= 0.75 or (cjk.startswith(prev_cjk) and (st - prev["start"]) <= 2.5))
                ):
                    prev["end"] = max(prev["end"], et)
                    prev["text"] = txt
                    prev["score"] = sc
                    continue

                if (
                    len(cjk) >= 1
                    and cjk in prev_cjk
                    and cur_dur <= 0.45
                    and gap <= 0.35
                ):
                    prev["end"] = max(prev["end"], et)
                    continue

        merged.append({"start": st, "end": et, "text": txt, "score": sc})

    final_spans: list[dict[str, Any]] = []
    for m in merged:
        if (m["end"] - m["start"]) >= 0.25 or m["score"] >= 0.88:
            final_spans.append({
                "id": len(final_spans) + 1,
                "start": m["start"],
                "end": m["end"],
                "text": m["text"],
                "score": m["score"],
            })
    return final_spans


def extract_ocr_spans(
    video_path: str | Path,
    w: int,
    h: int,
    roi_y0: int,
    roi_h: int,
    sample_fps: float = DEFAULT_SAMPLE_FPS,
    max_workers: int = DEFAULT_MAX_WORKERS,
    intra_threads: int = DEFAULT_INTRA_THREADS,
    ocr_device: str = "auto",
    hwaccel: str = "auto",
    ocr_factory: Callable[[], Any] | None = None,
    extra_static_texts: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract and coalesce hardsub spans using CPU-capped parallel RapidOCR."""
    runs, dec_stats = extract_visual_runs(
        video_path=video_path,
        w=w,
        h=h,
        roi_y0=roi_y0,
        roi_h=roi_h,
        sample_fps=sample_fps,
        hwaccel=hwaccel,
    )

    t_ocr0 = time.time()
    n_workers = max(1, min(int(max_workers), DEFAULT_MAX_WORKERS))
    ocr_results: list[tuple[str, float]] = [("", 0.0)] * len(runs)

    if runs:
        eff_workers = min(n_workers, len(runs))
        make_ocr = ocr_factory or (
            lambda: build_rapidocr(
                ocr_device=ocr_device,
                intra_threads=intra_threads,
                inter_threads=1,
            )
        )
        ocrs = [make_ocr() for _ in range(eff_workers)]

        def _ocr_shard(worker_id: int, items: list[tuple[int, dict[str, Any]]]) -> list[tuple[int, str, float]]:
            eng = ocrs[worker_id]
            out: list[tuple[int, str, float]] = []
            for ridx, r in items:
                res, _ = eng(r["mid_img"])
                if not res:
                    out.append((ridx, "", 0.0))
                    continue
                kept: list[tuple[float, float, str, float]] = []
                for box, txt, sc in res:
                    sc_f = float(sc)
                    if sc_f < 0.65:
                        continue
                    ys = [float(p[1]) for p in box]
                    xs = [float(p[0]) for p in box]
                    kept.append((min(ys), min(xs), str(txt).strip(), sc_f))
                kept.sort(key=lambda x: (round(x[0] / 18.0), x[1]))
                joined = "".join(x[2] for x in kept).strip()
                mean_sc = float(np.mean([x[3] for x in kept])) if kept else 0.0
                out.append((ridx, joined, mean_sc))
            return out

        indexed = list(enumerate(runs))
        shards = [indexed[i::eff_workers] for i in range(eff_workers)]
        with ThreadPoolExecutor(max_workers=eff_workers) as ex:
            futs = [ex.submit(_ocr_shard, wi, shards[wi]) for wi in range(eff_workers)]
            for fut in futs:
                for ridx, txt, sc in fut.result():
                    ocr_results[ridx] = (txt, sc)

    t_ocr = time.time() - t_ocr0
    dt = 1.0 / float(sample_fps)
    raw_spans: list[dict[str, Any]] = []
    for r, (txt, sc) in zip(runs, ocr_results):
        cleaned = strip_static_disclaimer_text(txt, extra_static_texts=extra_static_texts)
        if not clean_zh(cleaned):
            continue
        raw_spans.append({
            "start": round(r["start_idx"] * dt, 3),
            "end": round((r["end_idx"] + 1) * dt, 3),
            "text": cleaned,
            "score": round(sc, 3),
        })

    final_spans = coalesce_ocr_spans(raw_spans)
    stats = {
        **dec_stats,
        "workers": min(n_workers, len(runs)) if runs else 0,
        "merged_spans": len(final_spans),
        "ocr_s": round(t_ocr, 2),
        "total_extract_s": round(dec_stats["decode_and_diff_s"] + t_ocr, 2),
    }
    return final_spans, stats


def _resolve_or_calibrate_roi(
    vp: str,
    w: int,
    h: int,
    dur: float,
    workspace: str | Path | None,
    roi_ov: tuple[int, int] | None,
    ocr_device: str,
    force: bool,
    calib_out: str | None = None,
) -> dict[str, Any]:
    """Resolve manual --roi, reuse hub subtitle_roi.json, or calibrate via detect_hardsub_roi."""
    hub = resolve_hub_from_workspace(workspace)
    if roi_ov is not None:
        ry0, rh = roi_ov
        if ry0 >= h:
            raise ValueError(f"Manual --roi y0={ry0} exceeds video height {h}")
        rh = min(rh, h - ry0)
        if rh < 2:
            raise ValueError(f"Manual --roi ({ry0}, {rh}) leaves < 2px inside height {h}")
        roi: dict[str, Any] = {
            "has_hardsub": True,
            "hits": 0,
            "samples": 0,
            "roi_y0": int(ry0),
            "roi_h": int(rh),
            "med_text_h": 0.0,
            "static_excluded_bands": [],
            "unique_dynamic_texts": 0,
            "y_scan0": int(h * 0.55),
            "elapsed_s": 0.0,
            "source": "manual",
            "reused_from_hub": False,
        }
        if hub is not None:
            save_hub_subtitle_roi(hub, w, h, roi, source="manual", force=True)
    else:
        hub_roi = load_hub_subtitle_roi(hub, w, h) if (hub is not None and not force) else None
        if hub_roi is not None:
            roi = hub_roi
        else:
            roi = detect_hardsub_roi(vp, w, h, dur, ocr_device=ocr_device)
            if hub is not None and roi.get("has_hardsub"):
                save_hub_subtitle_roi(hub, w, h, roi, source="auto", force=False)

    if calib_out:
        try:
            render_roi_calibration_proof(vp, w, h, dur, roi, calib_out)
        except Exception as exc:
            warnings.warn(f"Failed to render ROI calibration proof ({exc})", RuntimeWarning, stacklevel=2)
    return roi


def run_hardsub_ocr(
    video_path: str | Path,
    workspace: str | Path | None = None,
    sample_fps: float = DEFAULT_SAMPLE_FPS,
    max_workers: int = DEFAULT_MAX_WORKERS,
    intra_threads: int = DEFAULT_INTRA_THREADS,
    ocr_device: str = "auto",
    hwaccel: str = "auto",
    force: bool = False,
    use_cache: bool = True,
    output_path: str | Path | None = None,
    roi_override: tuple[int, int] | list[int] | str | None = None,
    calibration_image_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run hardsub detection & OCR with hub ROI persistence and pure content-SHA-256 caching."""
    vp = str(video_path)
    src_sha = ap.content_sha256(vp)
    if src_sha == "missing":
        raise FileNotFoundError(f"Video file not found: {vp}")

    roi_ov = parse_roi_arg(roi_override)
    hint = workspace if workspace is not None else vp
    extra_key = {"roi": [int(roi_ov[0]), int(roi_ov[1])]} if roi_ov is not None else None
    cache_key = ocr_cache_key(
        src_sha,
        sample_fps=sample_fps,
        ocr_version=OCR_PIPELINE_VERSION,
        extra=extra_key,
    )
    cache_file = ap.global_cache_path("ocr_hardsub", cache_key, ".json", hint_path=hint)

    calib_out: str | None = None
    if calibration_image_path is not None:
        calib_out = os.path.abspath(str(calibration_image_path))
    elif workspace is not None:
        calib_out = os.path.join(os.path.abspath(str(workspace)), "frames", "audit", "roi_calibration.jpg")

    if use_cache and not force and os.path.isfile(cache_file):
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if isinstance(cached, dict) and cached.get("cache_key") == cache_key:
                cached["cache_hit"] = True
                if output_path is not None:
                    ap.atomic_write_json(output_path, cached)
                if calib_out and not os.path.exists(calib_out) and isinstance(cached.get("roi"), dict):
                    vinfo = cached.get("video_info") or {}
                    vw, vh, vdur = int(vinfo.get("width", 0)), int(vinfo.get("height", 0)), float(vinfo.get("duration_s", 0.0))
                    if vw > 0 and vh > 0:
                        try:
                            render_roi_calibration_proof(vp, vw, vh, vdur, cached["roi"], calib_out)
                        except Exception:
                            pass
                return cached
        except Exception:
            pass

    t0 = time.time()
    w, h, dur = probe_video_dims(vp)
    roi = _resolve_or_calibrate_roi(
        vp, w, h, dur,
        workspace=workspace,
        roi_ov=roi_ov,
        ocr_device=ocr_device,
        force=force,
        calib_out=calib_out,
    )

    if roi.get("has_hardsub"):
        static_texts = [
            str(sb.get("text", "")).strip()
            for sb in (roi.get("static_excluded_bands") or [])
            if str(sb.get("text", "")).strip()
        ]
        spans, ext_stats = extract_ocr_spans(
            vp,
            w,
            h,
            int(roi["roi_y0"]),
            int(roi["roi_h"]),
            sample_fps=sample_fps,
            max_workers=max_workers,
            intra_threads=intra_threads,
            ocr_device=ocr_device,
            hwaccel=hwaccel,
            extra_static_texts=static_texts or None,
        )
    else:
        spans, ext_stats = [], {}

    result: dict[str, Any] = {
        "ocr_version": OCR_PIPELINE_VERSION,
        "cache_key": cache_key,
        "src_sha256": src_sha,
        "cache_hit": False,
        "video_info": {"width": w, "height": h, "duration_s": round(dur, 3)},
        "has_hardsub": bool(roi.get("has_hardsub")),
        "roi": roi,
        "spans": spans,
        "stats": {**ext_stats, "total_wall_s": round(time.time() - t0, 2)},
    }

    if use_cache:
        ap.atomic_write_json(cache_file, result)
    if output_path is not None:
        ap.atomic_write_json(output_path, result)
    return result


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="AICN Hardsub OCR Extractor (v3.4.0)")
    parser.add_argument("--video", required=True, help="Path to source video file")
    parser.add_argument("--output", default=None, help="Optional JSON output file path")
    parser.add_argument("--workspace", default=None, help="Optional workspace path for cache & hub discovery")
    parser.add_argument("--roi", default=None, help="Manual hardsub ROI override 'y0,h' (e.g. 1280,156)")
    parser.add_argument("--sample-fps", type=float, default=DEFAULT_SAMPLE_FPS, help="Sampling FPS (default: 3.0)")
    parser.add_argument("--workers", type=int, default=DEFAULT_MAX_WORKERS, help="Max RapidOCR worker threads (<=4)")
    parser.add_argument("--intra-threads", type=int, default=DEFAULT_INTRA_THREADS, help="ONNX intra-op threads/worker")
    parser.add_argument("--ocr-device", choices=["auto", "cpu", "cuda"], default="auto", help="RapidOCR device")
    parser.add_argument("--hwaccel", choices=["auto", "cuda", "cpu"], default="auto", help="FFmpeg decode hwaccel")
    parser.add_argument("--force", action="store_true", help="Bypass cache read and recompute")
    parser.add_argument("--no-cache", action="store_true", help="Disable cache read and write")
    parser.add_argument("--probe-only", action="store_true", help="Only probe dims and detect hardsub ROI")

    args = parser.parse_args(argv)
    roi_ov = parse_roi_arg(args.roi)

    if args.probe_only:
        w, h, dur = probe_video_dims(args.video)
        calib_out = (
            os.path.join(os.path.abspath(str(args.workspace)), "frames", "audit", "roi_calibration.jpg")
            if args.workspace else None
        )
        roi = _resolve_or_calibrate_roi(
            args.video, w, h, dur,
            workspace=args.workspace,
            roi_ov=roi_ov,
            ocr_device=args.ocr_device,
            force=args.force,
            calib_out=calib_out,
        )

        out = {
            "video_info": {"width": w, "height": h, "duration_s": round(dur, 3)},
            "has_hardsub": bool(roi.get("has_hardsub")),
            "roi": roi,
        }
        if args.output:
            ap.atomic_write_json(args.output, out)
        print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)
        return 0

    res = run_hardsub_ocr(
        video_path=args.video,
        workspace=args.workspace,
        sample_fps=args.sample_fps,
        max_workers=args.workers,
        intra_threads=args.intra_threads,
        ocr_device=args.ocr_device,
        hwaccel=args.hwaccel,
        force=args.force,
        use_cache=not args.no_cache,
        output_path=args.output,
        roi_override=roi_ov,
    )
    print(
        f"[OCR] has_hardsub={res['has_hardsub']} spans={len(res['spans'])} "
        f"cache_hit={res['cache_hit']} wall={res.get('stats', {}).get('total_wall_s')}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
