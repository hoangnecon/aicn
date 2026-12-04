#!/usr/bin/env python3
"""
speaker_diar.py - CAM++ Speaker Diarization & Cross-Unit Series Bank (v3.3.0).

Thread-capped parallel sherpa-onnx CAM++ speaker embedding extraction,
two-stage single-unit clustering, cross-unit Series Speaker Bank
reconciliation, labeled speaker portrait contact sheets, and graceful
CPU/unavailable fallback.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.request
import warnings
from pathlib import Path
from typing import Any, Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import aicn_platform as ap  # noqa: E402

try:
    import sherpa_onnx
except ImportError:  # pragma: no cover
    sherpa_onnx = None  # type: ignore[assignment]

try:
    from sklearn.cluster import AgglomerativeClustering
except ImportError:  # pragma: no cover
    AgglomerativeClustering = None  # type: ignore[assignment,misc]

try:
    import soundfile as sf
except ImportError:  # pragma: no cover
    sf = None  # type: ignore[assignment]

try:
    from PIL import Image, ImageDraw, ImageFont, ImageOps
except ImportError:  # pragma: no cover
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]
    ImageFont = None  # type: ignore[assignment]
    ImageOps = None  # type: ignore[assignment]


DIAR_PIPELINE_VERSION = "diar-1.0"
DEFAULT_MAX_WORKERS = 4
DEFAULT_NUM_THREADS = 2
DEFAULT_CLUSTER_THRESH = 0.55
DEFAULT_BANK_MATCH_SIM = 0.62

CAMPP_MODEL_URLS = [
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
    "https://huggingface.co/csukuangfj/speaker-embedding-models/resolve/main/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
]

_SPK_ID_RE = re.compile(r"^SPK_(\d+)$")


def _valid_model_file(path: str | Path | None, min_bytes: int) -> str | None:
    if not path:
        return None
    p = os.path.abspath(str(path))
    try:
        if os.path.isfile(p) and os.path.getsize(p) >= int(min_bytes):
            return p
    except OSError:
        pass
    return None


def ensure_campplus_model(
    model_path: str | Path | None = None,
    hint_path: str | Path | None = None,
    allow_download: bool = True,
    min_bytes: int = 10_000_000,
) -> str | None:
    """Resolve or atomically download the CAM++ speaker embedding ONNX model."""
    hit = _valid_model_file(model_path, min_bytes)
    if hit:
        return hit

    env_path = os.environ.get("AICN_CAMPP_MODEL", "").strip()
    hit = _valid_model_file(env_path, min_bytes)
    if hit:
        return hit

    target = ap.global_cache_path("models", "campplus_zh_en", ".onnx", hint_path=hint_path)
    hit = _valid_model_file(target, min_bytes)
    if hit:
        return hit

    fallback_home = str(Path.home() / ".cache" / "aicn" / "models" / "campplus_zh_en.onnx")
    if not ap.same_path(target, fallback_home):
        hit = _valid_model_file(fallback_home, min_bytes)
        if hit:
            return hit

    if not allow_download:
        return None

    lock_path = target + ".lock"
    with ap.file_lock(lock_path, label="CAMPP-DL"):
        hit = _valid_model_file(target, min_bytes)
        if hit:
            return hit

        parent = os.path.dirname(target)
        if parent:
            os.makedirs(parent, exist_ok=True)

        tmp_path = f"{target}.{os.getpid()}.tmp"
        for url in CAMPP_MODEL_URLS:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "AICN/3.3.0"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    total = 0
                    with open(tmp_path, "wb") as out_f:
                        while True:
                            chunk = resp.read(1 << 20)
                            if not chunk:
                                break
                            out_f.write(chunk)
                            total += len(chunk)
                if total >= int(min_bytes) and os.path.isfile(tmp_path) and os.path.getsize(tmp_path) >= int(min_bytes):
                    os.replace(tmp_path, target)
                    return target
                warnings.warn(
                    f"Downloaded CAM++ model from {url} too small ({total} bytes < {min_bytes}); trying next mirror.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            except Exception as exc:
                warnings.warn(
                    f"Failed downloading CAM++ model from {url}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
            finally:
                if os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass

    warnings.warn("CAM++ speaker model unavailable and all downloads failed.", RuntimeWarning, stacklevel=2)
    return None


def is_diar_available(
    model_path: str | Path | None = None,
    hint_path: str | Path | None = None,
    allow_download: bool = False,
) -> bool:
    """Return True if sherpa_onnx, scikit-learn, and CAM++ ONNX model are available."""
    if sherpa_onnx is None or AgglomerativeClustering is None:
        return False
    return ensure_campplus_model(
        model_path=model_path,
        hint_path=hint_path,
        allow_download=allow_download,
    ) is not None


def _resample_to_16k(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1).astype(np.float32)
    elif arr.ndim > 2:
        arr = arr.reshape(-1).astype(np.float32)
    if int(orig_sr) == 16000 or len(arr) == 0:
        return arr
    from scipy.signal import resample_poly
    g = math.gcd(int(orig_sr), 16000)
    up = 16000 // g
    down = int(orig_sr) // g
    return resample_poly(arr, up, down).astype(np.float32)


def load_vocals_16k(vocals_or_array: str | Path | np.ndarray, sr: int = 16000) -> tuple[np.ndarray, int]:
    """Load mono 16 kHz float32 vocals from an ndarray or audio/video file path."""
    if isinstance(vocals_or_array, np.ndarray):
        return _resample_to_16k(vocals_or_array, sr), 16000

    vp = str(vocals_or_array)
    if sf is not None:
        try:
            audio, file_sr = sf.read(vp, dtype="float32", always_2d=False)
            return _resample_to_16k(audio, int(file_sr)), 16000
        except Exception:
            pass

    ff = ap.find_tool("ffmpeg")
    cmd = [
        ff, "-v", "error",
        "-i", vp,
        "-vn", "-ac", "1", "-ar", "16000",
        "-f", "f32le", "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=60)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Failed to decode vocals from {vp}: {err}")
    arr = np.frombuffer(res.stdout, dtype=np.float32).copy()
    return arr, 16000


def extract_speaker_embeddings(
    segs: list[dict[str, Any]],
    voc_audio: np.ndarray,
    sr: int = 16000,
    model_path: str | Path | None = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
    num_threads: int = DEFAULT_NUM_THREADS,
    extractor_factory: Callable[[], Any] | None = None,
) -> tuple[np.ndarray, list[bool], dict[str, Any]]:
    """Extract L2-normalized CAM++ speaker embeddings with thread-capped workers."""
    t0 = time.time()
    n = len(segs)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float32), [], {
            "workers": 0,
            "num_threads": int(num_threads),
            "valid_count": 0,
            "total_count": 0,
            "dim": 0,
            "elapsed_s": 0.0,
        }

    voc_arr, eff_sr = load_vocals_16k(voc_audio, sr=sr)
    n_samp = len(voc_arr)
    dur_s = n_samp / float(eff_sr) if eff_sr > 0 else 0.0

    n_workers = max(1, min(int(max_workers), DEFAULT_MAX_WORKERS, n))
    if extractor_factory is None:
        if sherpa_onnx is None:
            raise RuntimeError("sherpa_onnx is not installed")
        mpath = ensure_campplus_model(model_path=model_path, allow_download=True)
        if not mpath:
            raise RuntimeError("CAM++ model file is unavailable")

        def _default_factory() -> Any:
            cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=mpath,
                num_threads=int(num_threads),
                provider="cpu",
                debug=False,
            )
            return sherpa_onnx.SpeakerEmbeddingExtractor(cfg)

        make_ext = _default_factory
    else:
        make_ext = extractor_factory

    extractors = [make_ext() for _ in range(n_workers)]
    dim = int(getattr(extractors[0], "dim", 0) or 192)
    min_samp = int(0.15 * eff_sr)

    def _worker(wi: int, items: list[tuple[int, dict[str, Any]]]) -> list[tuple[int, np.ndarray, bool]]:
        ext = extractors[wi]
        out: list[tuple[int, np.ndarray, bool]] = []
        for idx, s in items:
            raw_st = float(s["start"])
            raw_et = float(s["end"])
            raw_dur = raw_et - raw_st
            if raw_dur < 0.15:
                out.append((idx, np.zeros(dim, dtype=np.float32), False))
                continue

            st, et = raw_st, raw_et
            if raw_dur < 0.45:
                mid = 0.5 * (st + et)
                st = max(0.0, mid - 0.25)
                et = min(dur_s, mid + 0.25)

            i0 = max(0, int(st * eff_sr))
            i1 = min(n_samp, int(et * eff_sr))
            chunk = voc_arr[i0:i1]
            if len(chunk) < min_samp:
                out.append((idx, np.zeros(dim, dtype=np.float32), False))
                continue

            stream = ext.create_stream()
            stream.accept_waveform(eff_sr, np.asarray(chunk, dtype=np.float32))
            stream.input_finished()
            if ext.is_ready(stream):
                emb = np.asarray(ext.compute(stream), dtype=np.float32).reshape(-1)
                norm = float(np.linalg.norm(emb))
                if norm > 1e-6 and len(emb) == dim:
                    out.append((idx, emb / norm, True))
                    continue
            out.append((idx, np.zeros(dim, dtype=np.float32), False))
        return out

    indexed = list(enumerate(segs))
    shards = [indexed[i::n_workers] for i in range(n_workers)]
    embs = np.zeros((n, dim), dtype=np.float32)
    valid = [False] * n
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_worker, wi, shards[wi]) for wi in range(n_workers)]
        for fut in futs:
            for idx, emb, ok in fut.result():
                embs[idx] = emb
                valid[idx] = ok

    stats = {
        "workers": n_workers,
        "num_threads": int(num_threads),
        "valid_count": sum(1 for v in valid if v),
        "total_count": n,
        "dim": dim,
        "elapsed_s": round(time.time() - t0, 2),
    }
    return embs, valid, stats


def _segment_rms(voc_audio: np.ndarray, sr: int, start: float, end: float) -> float:
    i0 = max(0, int(start * sr))
    i1 = min(len(voc_audio), int(end * sr))
    if i1 <= i0:
        return 0.0
    seg = voc_audio[i0:i1]
    return float(np.sqrt(np.mean(np.square(seg, dtype=np.float64)) + 1e-12))


def cluster_speakers_two_stage(
    segs: list[dict[str, Any]],
    embs: np.ndarray,
    valid: list[bool],
    voc_audio: np.ndarray,
    sr: int = 16000,
    thresh: float = DEFAULT_CLUSTER_THRESH,
    min_core_dur: float = 0.85,
    min_core_rms: float = 0.025,
) -> tuple[list[str], dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    """Two-stage single-unit clustering: core cosine clustering + centroid assignment."""
    n = len(segs)
    labels = ["SPK_UNK"] * n
    if n == 0:
        return labels, {}, {}

    voc_arr, eff_sr = load_vocals_16k(voc_audio, sr=sr)
    core_idx: list[int] = []
    for i, s in enumerate(segs):
        if not valid[i]:
            continue
        st, et = float(s["start"]), float(s["end"])
        dur = et - st
        if dur < min_core_dur:
            continue
        rms = _segment_rms(voc_arr, eff_sr, st, et)
        if rms >= min_core_rms:
            core_idx.append(i)

    if not core_idx:
        return labels, {}, {}

    centroids: dict[str, np.ndarray] = {}
    core_counts: dict[str, int] = {}

    if len(core_idx) == 1:
        idx0 = core_idx[0]
        mu = np.asarray(embs[idx0], dtype=np.float32).copy()
        norm = float(np.linalg.norm(mu))
        if norm > 1e-6:
            mu = mu / norm
        labels[idx0] = "SPK_01"
        centroids["SPK_01"] = mu
        core_counts["SPK_01"] = 1
        ordered_names = ["SPK_01"]
    else:
        if AgglomerativeClustering is None:
            raise RuntimeError("scikit-learn is not installed")
        core_embs = embs[core_idx]
        model = AgglomerativeClustering(
            n_clusters=None,
            metric="cosine",
            linkage="average",
            distance_threshold=float(thresh),
        )
        core_lbls = model.fit_predict(core_embs)

        counts: dict[int, int] = {}
        first_pos: dict[int, int] = {}
        for k, c in enumerate(core_lbls):
            ci = int(c)
            counts[ci] = counts.get(ci, 0) + 1
            if ci not in first_pos:
                first_pos[ci] = k
        ordered_c = [c for c, _ in sorted(counts.items(), key=lambda x: (-x[1], first_pos[x[0]]))]
        c_map = {c: f"SPK_{rank:02d}" for rank, c in enumerate(ordered_c, 1)}

        for c in ordered_c:
            name = c_map[c]
            members = [core_embs[k] for k, cl in enumerate(core_lbls) if int(cl) == c]
            mu = np.mean(members, axis=0).astype(np.float32)
            mu /= max(1e-6, float(np.linalg.norm(mu)))
            centroids[name] = mu
            core_counts[name] = counts[c]

        for k, orig_i in enumerate(core_idx):
            labels[orig_i] = c_map[int(core_lbls[k])]
        ordered_names = [c_map[c] for c in ordered_c]

    major_names = [nm for nm in ordered_names if core_counts[nm] >= 3] or ordered_names
    mat = np.stack([centroids[nm] for nm in major_names], axis=0)
    min_sim = max(0.35, 1.0 - float(thresh) - 0.08)

    for i in range(n):
        if labels[i] != "SPK_UNK" or not valid[i]:
            continue
        sims = mat @ embs[i]
        best_j = int(np.argmax(sims))
        if float(sims[best_j]) >= min_sim:
            labels[i] = major_names[best_j]

    cluster_meta: dict[str, dict[str, Any]] = {}
    for nm in ordered_names:
        cluster_meta[nm] = {
            "core_count": core_counts[nm],
            "total_count": sum(1 for lbl in labels if lbl == nm),
        }
    return labels, centroids, cluster_meta


def resolve_series_bank_path(
    workspace: str | Path | None = None,
    bank_path: str | Path | None = None,
) -> str | None:
    """Resolve series_speaker_bank.json explicitly or from workspace project_config.json / parent."""
    if bank_path:
        return os.path.abspath(str(bank_path))
    if not workspace:
        return None

    ws = Path(os.path.abspath(str(workspace)))
    cfg_cands = [
        ws / "config" / "project_config.json",
        ws / "data" / "project_config.json",
        ws / "project_config.json",
    ]
    hub: Path | None = None
    for cp in cfg_cands:
        if cp.is_file():
            try:
                cfg = json.loads(cp.read_text(encoding="utf-8"))
                rel = cfg.get("series_hub_rel")
                if rel:
                    cand = (ws / rel).resolve()
                    if cand.is_dir():
                        hub = cand
                        break
                abs_dir = cfg.get("series_hub_dir")
                if abs_dir:
                    cand = Path(abs_dir)
                    if cand.is_dir():
                        hub = cand
                        break
            except Exception:
                pass

    if hub is None:
        if ws.parent.name == "units":
            hub = ws.parent.parent
        elif (ws / "units").is_dir():
            hub = ws

    if hub is None:
        return None
    return str(hub / "config" / "series_speaker_bank.json")


def _parse_spk_num(spk_id: str) -> int:
    m = _SPK_ID_RE.match(str(spk_id or ""))
    return int(m.group(1)) if m else 0


def reconcile_with_series_bank(
    labels: list[str],
    centroids: dict[str, np.ndarray],
    cluster_meta: dict[str, dict[str, Any]],
    bank_path: str | Path,
    unit_id: str = "unit_01",
    match_sim: float = DEFAULT_BANK_MATCH_SIM,
    update_bank: bool = True,
) -> tuple[list[str], dict[str, np.ndarray], dict[str, str], dict[str, Any]]:
    """Greedy 1-to-1 cosine match against persistent Series Speaker Bank with idempotent updates."""
    bpath = os.path.abspath(str(bank_path))
    lock_path = bpath + ".lock"

    with ap.file_lock(lock_path, label="SPK-BANK"):
        if os.path.isfile(bpath):
            with open(bpath, "r", encoding="utf-8") as f:
                bank = json.load(f)
        else:
            bank = {"version": DIAR_PIPELINE_VERSION, "next_id": 1, "speakers": {}}

        speakers: dict[str, dict[str, Any]] = bank.setdefault("speakers", {})
        bank_was_empty = len(speakers) == 0

        max_existing = max([_parse_spk_num(k) for k in speakers.keys()], default=0)
        next_id = max(int(bank.get("next_id", 1)), max_existing + 1)

        bank_vecs: dict[str, np.ndarray] = {}
        for bid, entry in speakers.items():
            raw_c = entry.get("centroid")
            if raw_c:
                v = np.asarray(raw_c, dtype=np.float32)
                vn = float(np.linalg.norm(v))
                if vn > 1e-6:
                    bank_vecs[bid] = v / vn

        # Greedy 1-to-1 matching by descending cosine similarity
        pairs: list[tuple[float, str, str]] = []
        for l_spk, l_vec in centroids.items():
            lv = np.asarray(l_vec, dtype=np.float32)
            ln = float(np.linalg.norm(lv))
            if ln <= 1e-6:
                continue
            lv = lv / ln
            for b_spk, bv in bank_vecs.items():
                if len(bv) != len(lv):
                    continue
                sim = float(np.dot(lv, bv))
                if sim >= float(match_sim):
                    pairs.append((sim, l_spk, b_spk))

        pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
        local_to_bank: dict[str, str] = {}
        matched_bank: set[str] = set()
        for sim, l_spk, b_spk in pairs:
            if l_spk in local_to_bank or b_spk in matched_bank:
                continue
            local_to_bank[l_spk] = b_spk
            matched_bank.add(b_spk)

        # Register unmatched clusters (process highest core_count first so >=2-core
        # clusters populate an empty bank before deciding on 1-core singletons)
        ordered_unmatched = sorted(
            (k for k in centroids.keys() if k not in local_to_bank),
            key=lambda k: (-int((cluster_meta.get(k) or {}).get("core_count", 0)), k),
        )
        for l_spk in ordered_unmatched:
            core_cnt = int((cluster_meta.get(l_spk) or {}).get("core_count", 0))
            bank_currently_empty = bank_was_empty and not any(
                v != "SPK_UNK" for v in local_to_bank.values()
            )
            if core_cnt >= 2 or (bank_currently_empty and core_cnt >= 1):
                new_id = f"SPK_{next_id:02d}"
                next_id += 1
                local_to_bank[l_spk] = new_id
            else:
                local_to_bank[l_spk] = "SPK_UNK"

        if update_bank:
            for l_spk, target_id in local_to_bank.items():
                if target_id == "SPK_UNK":
                    continue
                core_cnt = max(1, int((cluster_meta.get(l_spk) or {}).get("core_count", 1)))
                lv = np.asarray(centroids[l_spk], dtype=np.float32)
                lv = lv / max(1e-6, float(np.linalg.norm(lv)))

                entry = speakers.get(target_id)
                if entry is None:
                    entry = {
                        "id": target_id,
                        "character_name": "",
                        "notes": "",
                        "centroid": [],
                        "unit_centroids": {},
                        "total_core_count": 0,
                    }
                    speakers[target_id] = entry

                u_map = entry.setdefault("unit_centroids", {})
                u_map[str(unit_id)] = {
                    "centroid": [round(float(x), 6) for x in lv],
                    "core_count": core_cnt,
                }

                acc = np.zeros_like(lv, dtype=np.float64)
                total_w = 0
                for u_info in u_map.values():
                    w = max(1, int(u_info.get("core_count", 1)))
                    uv = np.asarray(u_info["centroid"], dtype=np.float64)
                    un = float(np.linalg.norm(uv))
                    if un > 1e-6:
                        acc += w * (uv / un)
                        total_w += w
                gn = float(np.linalg.norm(acc))
                if gn > 1e-6:
                    acc /= gn
                entry["centroid"] = [round(float(x), 6) for x in acc]
                entry["total_core_count"] = total_w

            bank["version"] = DIAR_PIPELINE_VERSION
            bank["next_id"] = next_id
            ap.atomic_write_json(bpath, bank)

        new_labels = [
            local_to_bank.get(lbl, "SPK_UNK") if lbl != "SPK_UNK" else "SPK_UNK"
            for lbl in labels
        ]
        new_centroids: dict[str, np.ndarray] = {}
        for l_spk, target_id in local_to_bank.items():
            if target_id == "SPK_UNK":
                continue
            entry = speakers.get(target_id)
            if entry and entry.get("centroid"):
                bv = np.asarray(entry["centroid"], dtype=np.float32)
                bv /= max(1e-6, float(np.linalg.norm(bv)))
                new_centroids[target_id] = bv
            else:
                new_centroids[target_id] = centroids[l_spk]

        speaker_names = {
            bid: str(entry.get("character_name") or "").strip()
            for bid, entry in speakers.items()
            if str(entry.get("character_name") or "").strip()
        }
        bank_summary = {
            "bank_path": bpath,
            "unit_id": str(unit_id),
            "speakers_in_bank": len(speakers),
            "mapping": dict(local_to_bank),
            "speaker_names": speaker_names,
            "updated": bool(update_bank),
        }
        return new_labels, new_centroids, local_to_bank, bank_summary


def select_cleanest_frames_for_speakers(
    segs: list[dict[str, Any]],
    labels: list[str],
    embs: np.ndarray,
    valid: list[bool],
    centroids: dict[str, np.ndarray],
    voc_audio: np.ndarray,
    sr: int = 16000,
    frames_per_speaker: int = 3,
    max_speakers: int = 12,
    min_spacing_s: float = 3.0,
) -> dict[str, list[dict[str, Any]]]:
    """Select 2-3 cleanest, well-spaced timestamp candidates per clustered speaker."""
    voc_arr, eff_sr = load_vocals_16k(voc_audio, sr=sr)
    by_spk: dict[str, list[int]] = {}
    for idx, lbl in enumerate(labels):
        if not lbl or lbl == "SPK_UNK":
            continue
        by_spk.setdefault(lbl, []).append(idx)

    ordered_spks = sorted(by_spk.keys(), key=lambda k: (-len(by_spk[k]), k))[:max(1, int(max_speakers))]
    picks: dict[str, list[dict[str, Any]]] = {}

    for spk in ordered_spks:
        idxs = by_spk[spk]
        mu = centroids.get(spk)
        cands: list[dict[str, Any]] = []
        for idx in idxs:
            s = segs[idx]
            st, et = float(s["start"]), float(s["end"])
            dur = max(0.0, et - st)
            mid = round(0.5 * (st + et), 3)
            rms = _segment_rms(voc_arr, eff_sr, st, et)
            if valid[idx] and mu is not None and len(embs) > idx and embs.shape[1] == len(mu):
                sim = float(np.dot(embs[idx], mu))
            else:
                sim = 0.0

            if 0.8 <= dur <= 3.5:
                dur_bonus = 1.0
            elif dur < 0.8:
                dur_bonus = max(0.0, dur / 0.8)
            else:
                dur_bonus = max(0.4, 1.0 - 0.1 * (dur - 3.5))
            rms_bonus = min(1.0, rms / 0.08)
            quality = 0.55 * max(0.0, sim) + 0.25 * dur_bonus + 0.20 * rms_bonus

            cands.append({
                "seg_idx": idx,
                "seg_id": s.get("id", idx + 1),
                "ts": mid,
                "start": st,
                "end": et,
                "text": str(s.get("text", "")).strip()[:40],
                "sim": round(sim, 3),
                "rms": round(rms, 4),
                "quality": round(quality, 3),
                "cue_count": len(idxs),
            })

        cands.sort(key=lambda c: (-c["quality"], c["seg_idx"]))
        chosen: list[dict[str, Any]] = []
        for cand in cands:
            if all(abs(cand["ts"] - ch["ts"]) >= float(min_spacing_s) for ch in chosen):
                chosen.append(cand)
                if len(chosen) >= int(frames_per_speaker):
                    break
        if len(chosen) < int(frames_per_speaker):
            chosen_idxs = {ch["seg_idx"] for ch in chosen}
            for cand in cands:
                if cand["seg_idx"] not in chosen_idxs:
                    chosen.append(cand)
                    chosen_idxs.add(cand["seg_idx"])
                    if len(chosen) >= int(frames_per_speaker):
                        break
        chosen.sort(key=lambda c: c["ts"])
        picks[spk] = chosen
    return picks


def _load_cjk_font(size: int) -> Any:
    if ImageFont is None:
        return None
    candidates: list[str] = []
    if ap.is_windows():
        win_dir = os.environ.get("WINDIR", r"C:\Windows")
        fdir = os.path.join(win_dir, "Fonts")
        candidates.extend([
            os.path.join(fdir, "msyh.ttc"),
            os.path.join(fdir, "msyhbd.ttc"),
            os.path.join(fdir, "simhei.ttf"),
            os.path.join(fdir, "simsun.ttc"),
            os.path.join(fdir, "segoeui.ttf"),
        ])
    elif ap.is_macos():
        candidates.extend([
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/STHeiti Light.ttc",
            "/Library/Fonts/Arial Unicode.ttf",
        ])
    else:
        candidates.extend([
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ])
    for cp in candidates:
        if os.path.isfile(cp):
            try:
                return ImageFont.truetype(cp, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _extract_frame_ffmpeg(video_path: str | Path, ts: float, thumb_w: int, thumb_h: int) -> Any:
    ff = ap.find_tool("ffmpeg")
    vf = (
        f"scale={int(thumb_w)}:{int(thumb_h)}:force_original_aspect_ratio=decrease,"
        f"pad={int(thumb_w)}:{int(thumb_h)}:(ow-iw)/2:(oh-ih)/2:color=black"
    )
    cmd = [
        ff, "-v", "error",
        "-ss", f"{max(0.0, float(ts)):.3f}",
        "-i", str(video_path),
        "-frames:v", "1",
        "-vf", vf,
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=15)
    if res.returncode == 0 and res.stdout:
        return Image.open(io.BytesIO(res.stdout)).convert("RGB")
    return Image.new("RGB", (thumb_w, thumb_h), (28, 28, 32))


def _coerce_tile_image(raw: Any, thumb_w: int, thumb_h: int) -> Any:
    if isinstance(raw, Image.Image):
        img = raw.convert("RGB")
    else:
        arr = np.asarray(raw)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        elif arr.ndim == 3 and arr.shape[2] >= 3:
            # Assume BGR from OpenCV if ndarray; channel order doesn't break RGB Pillow image
            arr = arr[:, :, :3][:, :, ::-1]
        img = Image.fromarray(arr.astype(np.uint8)).convert("RGB")
    if img.size != (thumb_w, thumb_h):
        img = ImageOps.pad(img, (thumb_w, thumb_h), color=(0, 0, 0))
    return img


def render_speaker_portraits(
    video_path: str | Path,
    speaker_picks: dict[str, list[dict[str, Any]]],
    output_path: str | Path,
    thumb_w: int = 360,
    thumb_h: int = 240,
    frame_extractor: Callable[[str | Path, float], Any] | None = None,
    speaker_names: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Render a labeled speaker portrait contact sheet JPEG atomically."""
    if Image is None:
        raise RuntimeError("Pillow is required to render speaker portraits")

    t0 = time.time()
    out_abs = os.path.abspath(str(output_path))
    parent = os.path.dirname(out_abs)
    if parent:
        os.makedirs(parent, exist_ok=True)

    speakers = sorted(
        (spk for spk in speaker_picks.keys() if speaker_picks[spk]),
        key=lambda s: (_parse_spk_num(s) or 999999, s),
    )
    font_hdr = _load_cjk_font(18)
    font_lbl = _load_cjk_font(14)

    if not speakers:
        sheet = Image.new("RGB", (640, 120), (20, 22, 26))
        draw = ImageDraw.Draw(sheet)
        draw.text((20, 48), "No speaker clusters available for portrait sheet.", fill=(220, 220, 220), font=font_hdr)
        total_frames = 0
    else:
        n_cols = max(len(speaker_picks[s]) for s in speakers)
        sidebar_w = 150
        pad_x = 12
        pad_y = 12
        header_h = 40
        caption_h = 28
        row_h = thumb_h + caption_h + pad_y
        sheet_w = sidebar_w + n_cols * (thumb_w + pad_x) + pad_x
        sheet_h = header_h + len(speakers) * row_h + pad_y

        tasks: list[tuple[int, int, float]] = []
        for row_idx, spk in enumerate(speakers):
            for col_idx, pick in enumerate(speaker_picks[spk]):
                tasks.append((row_idx, col_idx, float(pick["ts"])))

        def _fetch_tile(task: tuple[int, int, float]) -> tuple[int, int, Any]:
            r_i, c_i, ts = task
            try:
                if frame_extractor is not None:
                    tile = _coerce_tile_image(frame_extractor(video_path, ts), thumb_w, thumb_h)
                else:
                    tile = _extract_frame_ffmpeg(video_path, ts, thumb_w, thumb_h)
            except Exception:
                tile = Image.new("RGB", (thumb_w, thumb_h), (40, 32, 32))
            return r_i, c_i, tile

        tiles: dict[tuple[int, int], Any] = {}
        with ThreadPoolExecutor(max_workers=min(DEFAULT_MAX_WORKERS, max(1, len(tasks)))) as ex:
            for r_i, c_i, tile in ex.map(_fetch_tile, tasks):
                tiles[(r_i, c_i)] = tile

        sheet = Image.new("RGB", (sheet_w, sheet_h), (18, 20, 24))
        draw = ImageDraw.Draw(sheet)
        draw.rectangle([0, 0, sheet_w, header_h], fill=(32, 36, 44))
        draw.text(
            (14, 10),
            f"AICN Speaker Portraits ({len(speakers)} speakers)",
            fill=(245, 245, 245),
            font=font_hdr,
        )

        total_frames = 0
        for row_idx, spk in enumerate(speakers):
            y0 = header_h + pad_y + row_idx * row_h
            picks = speaker_picks[spk]
            cue_count = picks[0].get("cue_count", len(picks))
            char_name = str((speaker_names or {}).get(spk) or "").strip()
            draw.rectangle([8, y0, sidebar_w - 8, y0 + thumb_h + caption_h], fill=(30, 34, 42))
            draw.text((18, y0 + 18), spk, fill=(110, 215, 255), font=font_hdr)
            if char_name:
                draw.text((18, y0 + 44), char_name[:14], fill=(255, 220, 130), font=font_lbl)
                draw.text((18, y0 + 68), f"{cue_count} cues", fill=(210, 210, 215), font=font_lbl)
            else:
                draw.text((18, y0 + 48), f"{cue_count} cues", fill=(210, 210, 215), font=font_lbl)

            for col_idx, pick in enumerate(picks):
                x0 = sidebar_w + pad_x + col_idx * (thumb_w + pad_x)
                ts = float(pick["ts"])
                tile = tiles[(row_idx, col_idx)]
                sheet.paste(tile, (x0, y0))
                draw.rectangle([x0, y0 + thumb_h, x0 + thumb_w, y0 + thumb_h + caption_h], fill=(28, 30, 36))
                snip = str(pick.get("text", "")).strip()
                cap = f"t={ts:.1f}s  {snip}" if snip else f"t={ts:.1f}s"
                draw.text((x0 + 6, y0 + thumb_h + 5), cap[:34], fill=(235, 235, 235), font=font_lbl)
                total_frames += 1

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

    sha = hashlib.sha256(Path(out_abs).read_bytes()).hexdigest()
    return {
        "path": out_abs,
        "sha256": sha,
        "speakers_rendered": len(speakers),
        "total_frames": total_frames,
        "width": sheet.width,
        "height": sheet.height,
        "elapsed_s": round(time.time() - t0, 2),
    }


def diarize_segments(
    segs: list[dict[str, Any]],
    voc_audio: str | Path | np.ndarray,
    video_path: str | Path | None = None,
    workspace: str | Path | None = None,
    bank_path: str | Path | None = None,
    unit_id: str | None = None,
    model_path: str | Path | None = None,
    portraits_path: str | Path | None = None,
    thresh: float = DEFAULT_CLUSTER_THRESH,
    max_workers: int = DEFAULT_MAX_WORKERS,
    num_threads: int = DEFAULT_NUM_THREADS,
    allow_download: bool = True,
    update_bank: bool = True,
) -> dict[str, Any]:
    """Run CAM++ speaker diarization + optional Series Bank + optional speaker portraits."""
    t0 = time.time()
    out_segs = [dict(s) for s in segs]

    if sherpa_onnx is None or AgglomerativeClustering is None:
        reason = "sherpa_onnx or scikit-learn unavailable"
        for s in out_segs:
            s["speaker_cluster"] = "SPK_UNK"
        return {
            "available": False,
            "reason": reason,
            "diar_version": DIAR_PIPELINE_VERSION,
            "segments": out_segs,
            "clusters": {},
            "bank": None,
            "portraits": None,
            "stats": {"total_wall_s": round(time.time() - t0, 2)},
        }

    mpath = ensure_campplus_model(
        model_path=model_path,
        hint_path=workspace or video_path,
        allow_download=allow_download,
    )
    if not mpath:
        for s in out_segs:
            s["speaker_cluster"] = "SPK_UNK"
        return {
            "available": False,
            "reason": "CAM++ model unavailable",
            "diar_version": DIAR_PIPELINE_VERSION,
            "segments": out_segs,
            "clusters": {},
            "bank": None,
            "portraits": None,
            "stats": {"total_wall_s": round(time.time() - t0, 2)},
        }

    voc_arr, sr = load_vocals_16k(voc_audio)
    embs, valid, ext_stats = extract_speaker_embeddings(
        out_segs,
        voc_arr,
        sr=sr,
        model_path=mpath,
        max_workers=max_workers,
        num_threads=num_threads,
    )
    labels, centroids, cluster_meta = cluster_speakers_two_stage(
        out_segs,
        embs,
        valid,
        voc_arr,
        sr=sr,
        thresh=thresh,
    )

    eff_bank = resolve_series_bank_path(workspace=workspace, bank_path=bank_path)
    bank_info: dict[str, Any] | None = None
    core_counts_by_label: dict[str, int] = {k: int(v.get("core_count", 0)) for k, v in cluster_meta.items()}
    if eff_bank:
        eff_uid = unit_id or (Path(os.path.abspath(str(workspace))).name if workspace else "unit_01")
        labels, centroids, mapping, bank_info = reconcile_with_series_bank(
            labels,
            centroids,
            cluster_meta,
            eff_bank,
            unit_id=eff_uid,
            update_bank=update_bank,
        )
        core_counts_by_label = {}
        for l_spk, b_spk in mapping.items():
            if b_spk != "SPK_UNK":
                core_counts_by_label[b_spk] = int((cluster_meta.get(l_spk) or {}).get("core_count", 0))

    for s, lbl in zip(out_segs, labels):
        s["speaker_cluster"] = lbl

    cluster_summary: dict[str, dict[str, Any]] = {}
    for lbl in sorted({l for l in labels if l != "SPK_UNK"}):
        cluster_summary[lbl] = {
            "count": sum(1 for x in labels if x == lbl),
            "core_count": core_counts_by_label.get(lbl, 0),
        }

    eff_portraits = str(portraits_path) if portraits_path else (
        os.path.join(os.path.abspath(str(workspace)), "frames", "audit", "speaker_portraits.jpg")
        if workspace else None
    )
    portraits_info: dict[str, Any] | None = None
    if eff_portraits and video_path and os.path.isfile(str(video_path)):
        if Image is None:
            warnings.warn(
                "Pillow is unavailable; skipping speaker_portraits.jpg rendering.",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            picks = select_cleanest_frames_for_speakers(out_segs, labels, embs, valid, centroids, voc_arr, sr=sr)
            portraits_info = render_speaker_portraits(
                video_path,
                picks,
                eff_portraits,
                speaker_names=(bank_info or {}).get("speaker_names"),
            )

    return {
        "available": True,
        "reason": None,
        "diar_version": DIAR_PIPELINE_VERSION,
        "segments": out_segs,
        "clusters": cluster_summary,
        "bank": bank_info,
        "portraits": portraits_info,
        "stats": {**ext_stats, "total_wall_s": round(time.time() - t0, 2)},
    }


def _load_segments_json(path: str | Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        if isinstance(data.get("spans"), list):
            return data["spans"]
        if isinstance(data.get("segments"), list):
            return data["segments"]
    raise ValueError(f"Unsupported segments JSON format in {path}")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="AICN CAM++ Speaker Diarization (v3.3.0)")
    parser.add_argument("--segments", required=True, help="Input segments JSON (list or {spans/segments: [...]})")
    parser.add_argument("--vocals", required=True, help="Input vocals audio file (WAV/FLAC/etc.)")
    parser.add_argument("--video", default=None, help="Optional source video for speaker portrait sheet")
    parser.add_argument("--workspace", default=None, help="Optional unit workspace path")
    parser.add_argument("--output", default=None, help="Optional output diarization JSON path")
    parser.add_argument("--bank", default=None, help="Optional series_speaker_bank.json path")
    parser.add_argument("--unit-id", default=None, help="Unit ID stored in series speaker bank")
    parser.add_argument("--portraits", default=None, help="Optional output JPEG path for speaker portraits")
    parser.add_argument("--model", default=None, help="Explicit CAM++ ONNX model path")
    parser.add_argument("--thresh", type=float, default=DEFAULT_CLUSTER_THRESH, help="Cosine distance threshold")
    parser.add_argument("--workers", type=int, default=DEFAULT_MAX_WORKERS, help="Max CAM++ worker threads (<=4)")
    parser.add_argument("--threads", type=int, default=DEFAULT_NUM_THREADS, help="ONNX threads per worker")
    parser.add_argument("--no-download", action="store_true", help="Disable auto-download of CAM++ model")
    parser.add_argument("--no-bank-update", action="store_true", help="Match against bank without modifying it")

    args = parser.parse_args(argv)
    segs = _load_segments_json(args.segments)
    res = diarize_segments(
        segs=segs,
        voc_audio=args.vocals,
        video_path=args.video,
        workspace=args.workspace,
        bank_path=args.bank,
        unit_id=args.unit_id,
        model_path=args.model,
        portraits_path=args.portraits,
        thresh=args.thresh,
        max_workers=args.workers,
        num_threads=args.threads,
        allow_download=not args.no_download,
        update_bank=not args.no_bank_update,
    )
    if args.output:
        ap.atomic_write_json(args.output, res)

    top_clusters = sorted(res["clusters"].items(), key=lambda x: (-x[1]["count"], x[0]))[:5]
    print(
        f"[DIAR] available={res['available']} segs={len(res['segments'])} "
        f"valid={res['stats'].get('valid_count', 0)} top={top_clusters} "
        f"wall={res['stats'].get('total_wall_s')}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
