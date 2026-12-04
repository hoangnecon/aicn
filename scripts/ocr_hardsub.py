#!/usr/bin/env python3
"""
ocr_hardsub.py - Hardcoded Chinese Subtitle Extraction (v3.3.0).

Fast bottom-ROI hardsub detector, NVDEC/CPU crop+downscale decode,
stroke-outline mask differencing, CPU-capped parallel RapidOCR,
progressive/bouncing subtitle micro-chunk coalescing, and pure
content-SHA-256 caching via aicn_platform.py.
"""

from __future__ import annotations

import argparse
import difflib
import json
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


OCR_PIPELINE_VERSION = "ocr-1.0"
DEFAULT_SAMPLE_FPS = 3.0
DEFAULT_MAX_WORKERS = 4
DEFAULT_INTRA_THREADS = 2

_CJK_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]+")
_STROKE_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))


def clean_zh(text: str) -> str:
    """Keep only CJK ideographs and ASCII alphanumeric characters."""
    return "".join(_CJK_RE.findall(text or ""))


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


def detect_hardsub_roi(
    video_path: str | Path,
    w: int,
    h: int,
    dur: float,
    ocr: Any = None,
    n_samples: int = 24,
    ocr_device: str = "auto",
) -> dict[str, Any]:
    """Probe the bottom 35% of sampled frames to detect centered hardsubs and ROI bounds."""
    t0 = time.time()
    vp = str(video_path)
    n_samples = max(1, int(n_samples))
    y_scan0 = int(h * 0.65)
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

    y_mins: list[float] = []
    y_maxs: list[float] = []
    heights: list[float] = []
    hits = 0

    for bgr_s in frames:
        res, _ = ocr(bgr_s)
        if not res:
            continue
        sw = max(1, int(bgr_s.shape[1]))
        good: list[tuple[float, float, float]] = []
        for box, txt, score in res:
            if float(score) < 0.70 or len(clean_zh(txt)) < 2:
                continue
            ys = [float(p[1]) / scale for p in box]
            xs = [float(p[0]) for p in box]
            cx = 0.5 * (min(xs) + max(xs)) / sw
            if 0.18 <= cx <= 0.82:
                y0_b = min(ys)
                y1_b = max(ys)
                good.append((y0_b, y1_b, y1_b - y0_b))
        if good:
            hits += 1
            for y0_b, y1_b, bh in good:
                y_mins.append(y_scan0 + y0_b)
                y_maxs.append(y_scan0 + y1_b)
                heights.append(bh)

    elapsed = round(time.time() - t0, 2)
    min_hits = min(6, max(2, n_samples // 4))
    if not y_mins:
        return {
            "has_hardsub": False,
            "hits": 0,
            "samples": n_samples,
            "roi_y0": None,
            "roi_h": None,
            "med_text_h": 0.0,
            "elapsed_s": elapsed,
        }

    med_h = float(np.median(heights))
    roi_y0 = max(0, int(np.percentile(y_mins, 5) - med_h * 0.55))
    roi_y1 = min(int(h), int(np.percentile(y_maxs, 95) + med_h * 0.55))
    roi_h = max(64, ((roi_y1 - roi_y0 + 1) // 2) * 2)
    if h >= 64:
        roi_h = min(roi_h, (int(h) // 2) * 2)
    else:
        roi_h = int(h)
    roi_y0 = max(0, min(roi_y0, int(h) - roi_h))

    return {
        "has_hardsub": bool(hits >= min_hits),
        "hits": hits,
        "samples": n_samples,
        "roi_y0": roi_y0,
        "roi_h": roi_h,
        "med_text_h": round(med_h, 1),
        "elapsed_s": elapsed,
    }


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
        if not clean_zh(txt):
            continue
        raw_spans.append({
            "start": round(r["start_idx"] * dt, 3),
            "end": round((r["end_idx"] + 1) * dt, 3),
            "text": txt,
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
) -> dict[str, Any]:
    """Run hardsub detection & OCR with pure content-SHA-256 caching."""
    vp = str(video_path)
    src_sha = ap.content_sha256(vp)
    if src_sha == "missing":
        raise FileNotFoundError(f"Video file not found: {vp}")

    hint = workspace if workspace is not None else vp
    cache_key = ocr_cache_key(src_sha, sample_fps=sample_fps, ocr_version=OCR_PIPELINE_VERSION)
    cache_file = ap.global_cache_path("ocr_hardsub", cache_key, ".json", hint_path=hint)

    if use_cache and not force and os.path.isfile(cache_file):
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if isinstance(cached, dict) and cached.get("cache_key") == cache_key:
                cached["cache_hit"] = True
                if output_path is not None:
                    ap.atomic_write_json(output_path, cached)
                return cached
        except Exception:
            pass

    t0 = time.time()
    w, h, dur = probe_video_dims(vp)
    roi = detect_hardsub_roi(vp, w, h, dur, ocr_device=ocr_device)

    if roi.get("has_hardsub"):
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

    parser = argparse.ArgumentParser(description="AICN Hardsub OCR Extractor (v3.3.0)")
    parser.add_argument("--video", required=True, help="Path to source video file")
    parser.add_argument("--output", default=None, help="Optional JSON output file path")
    parser.add_argument("--workspace", default=None, help="Optional workspace path for cache discovery")
    parser.add_argument("--sample-fps", type=float, default=DEFAULT_SAMPLE_FPS, help="Sampling FPS (default: 3.0)")
    parser.add_argument("--workers", type=int, default=DEFAULT_MAX_WORKERS, help="Max RapidOCR worker threads (<=4)")
    parser.add_argument("--intra-threads", type=int, default=DEFAULT_INTRA_THREADS, help="ONNX intra-op threads/worker")
    parser.add_argument("--ocr-device", choices=["auto", "cpu", "cuda"], default="auto", help="RapidOCR device")
    parser.add_argument("--hwaccel", choices=["auto", "cuda", "cpu"], default="auto", help="FFmpeg decode hwaccel")
    parser.add_argument("--force", action="store_true", help="Bypass cache read and recompute")
    parser.add_argument("--no-cache", action="store_true", help="Disable cache read and write")
    parser.add_argument("--probe-only", action="store_true", help="Only probe dims and detect hardsub ROI")

    args = parser.parse_args(argv)

    if args.probe_only:
        w, h, dur = probe_video_dims(args.video)
        roi = detect_hardsub_roi(args.video, w, h, dur, ocr_device=args.ocr_device)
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
    )
    print(
        f"[OCR] has_hardsub={res['has_hardsub']} spans={len(res['spans'])} "
        f"cache_hit={res['cache_hit']} wall={res.get('stats', {}).get('total_wall_s')}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
