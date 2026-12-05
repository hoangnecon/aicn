"""Unit tests for Stage 1 Hybrid OCR + Micro-Whisper + Batched Whisper + CAM++ integration (v3.3.0)."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCRIPTS = os.path.join(ROOT, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import aicn_platform as ap  # noqa: E402
import cicd_gate  # noqa: E402
import run_asr_and_scan as ras  # noqa: E402

_AICN_SPEC = importlib.util.spec_from_file_location("aicn", os.path.join(SCRIPTS, "aicn.py"))
aicn = importlib.util.module_from_spec(_AICN_SPEC)
_AICN_SPEC.loader.exec_module(aicn)


def _make_fake_seg(start: float, end: float, text: str, avg_logprob: float = -0.2, no_speech_prob: float = 0.05):
    return type("_Seg", (), {
        "start": start,
        "end": end,
        "text": text,
        "avg_logprob": avg_logprob,
        "no_speech_prob": no_speech_prob,
        "compression_ratio": 1.0,
        "words": None,
    })()


def _make_unit(base_dir: Path, name: str, wave: np.ndarray, sr: int = 16000) -> str:
    u = base_dir / "hub" / "units" / name
    for sub in ("data", "config", "source", "media/stems", ".cicd", ".cache"):
        (u / sub).mkdir(parents=True, exist_ok=True)
    (u / "source" / "master_source.mp4").write_bytes(b"fake-video-bytes-0001")
    sf.write(str(u / "media" / "stems" / "vocals.wav"), wave, sr)
    sf.write(str(u / "media" / "stems" / "accomp.wav"), wave, sr)
    (u / "data" / "00_video_profile.json").write_text(
        json.dumps({"duration": len(wave) / sr, "source_video": "source/master_source.mp4", "localization_mode": "voice_dub"}),
        encoding="utf-8",
    )
    (u / "config" / "project_config.json").write_text(
        json.dumps({"source_language": "zh", "localization_mode": "voice_dub"}),
        encoding="utf-8",
    )
    cicd_gate.write_gate_token(
        str(u), 0, "Stage 0", [{"id": "ok", "weight": 100, "passed": True, "detail": "ok"}], {}, ["data/00_video_profile.json"]
    )
    return str(u)


class TestPlatformKeysAndBatchSize(unittest.TestCase):
    def test_stage1_asr_key_backward_compat_and_hybrid_separation(self):
        k_none = ap.stage1_asr_key("src1", "voc1", "large-v3", "zh")
        k_whisp = ap.stage1_asr_key("src1", "voc1", "large-v3", "zh", mode="whisper")
        k_auto = ap.stage1_asr_key("src1", "voc1", "large-v3", "zh", mode="auto")
        k_auto_roi = ap.stage1_asr_key("src1", "voc1", "large-v3", "zh", mode="auto", roi=(1280, 156))
        k_whisp_roi = ap.stage1_asr_key("src1", "voc1", "large-v3", "zh", mode="whisper", roi=(1280, 156))
        k_ocr = ap.stage1_asr_key("src1", "voc1", "large-v3", "zh", mode="ocr")

        self.assertEqual(k_none, k_whisp)
        self.assertEqual(k_none, k_whisp_roi)
        self.assertNotEqual(k_none, k_auto)
        self.assertNotEqual(k_auto, k_auto_roi)
        self.assertNotEqual(k_none, k_ocr)
        self.assertNotEqual(k_auto, k_ocr)
        self.assertEqual(ras._stage1_asr_key("src1", "voc1", "large-v3", "zh", mode="auto"), k_auto)
        self.assertEqual(ras._stage1_asr_key("src1", "voc1", "large-v3", "zh", mode="auto", roi=(1280, 156)), k_auto_roi)

    def test_detect_whisper_batch_size(self):
        self.assertEqual(ap.detect_whisper_batch_size({"backend": "cuda", "vram_gb": 6.0, "cuda": True}), 8)
        self.assertEqual(ap.detect_whisper_batch_size({"backend": "cuda", "vram_gb": 12.0, "cuda": True}), 16)
        self.assertEqual(ap.detect_whisper_batch_size({"backend": "cpu", "vram_gb": None, "cuda": False}), 4)

    def test_aicn_stage1_key_reads_mode_from_asr_cache(self):
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "unit_01"
            (ws / "source").mkdir(parents=True)
            (ws / "media" / "stems").mkdir(parents=True)
            (ws / ".cache").mkdir(parents=True)
            (ws / "config").mkdir(parents=True)
            (ws / "source" / "master_source.mp4").write_bytes(b"src")
            (ws / "media" / "stems" / "vocals.wav").write_bytes(b"voc")
            (ws / "config" / "project_config.json").write_text(json.dumps({"source_language": "zh"}), encoding="utf-8")
            (ws / ".cache" / "stage1_asr_cache.json").write_text(
                json.dumps({"model": "large-v3", "source_lang": "zh", "mode": "auto", "roi": [1280, 156]}),
                encoding="utf-8",
            )
            k_aicn = aicn.stage1_key(str(ws))
            k_expected = ap.stage1_asr_key(
                ap.content_sha256(ws / "source" / "master_source.mp4"),
                ap.content_sha256(ws / "media" / "stems" / "vocals.wav"),
                "large-v3",
                "zh",
                mode="auto",
                roi=[1280, 156],
            )
            self.assertEqual(k_aicn, k_expected)


class TestHybridHelpers(unittest.TestCase):
    def test_vocal_gate_ocr_spans_drops_silent_overlays(self):
        sr = 16000
        voc = np.zeros(sr * 10, dtype=np.float32)
        voc[int(4.0 * sr):int(5.5 * sr)] = 0.05  # spoken audio 4.0-5.5s
        voice_mask = np.zeros(200, dtype=bool)
        voice_mask[80:110] = True  # 4.0-5.5s in 50ms hops

        spans = [
            {"id": 1, "start": 0.5, "end": 2.0, "text": "第一集", "score": 0.99},  # silent title card
            {"id": 2, "start": 4.1, "end": 5.4, "text": "有话好好说", "score": 0.97},
            {"id": 3, "start": 4.2, "end": 5.2, "text": "影视效果 内容虚构 无不良导向", "score": 0.98},
        ]
        kept, dropped = ras.vocal_gate_ocr_spans(spans, voice_mask, voc, sr=sr)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["text"], "有话好好说")
        self.assertEqual(kept[0]["source"], "ocr_hardsub")
        self.assertEqual(len(dropped), 1)
        self.assertEqual(dropped[0]["text"], "第一集")

    def test_find_hybrid_micro_whisper_gaps_bursts_and_unprobed_vocal_runs(self):
        # 25 seconds = 500 hops (50ms each)
        voice_mask = np.zeros(500, dtype=bool)
        # Covered speech: 1.0-3.0s
        voice_mask[20:60] = True
        segs = [{"id": 1, "start": 1.0, "end": 3.0, "text": "你好"}]

        # Failing loud burst: 5.0-7.0s (hops 100..140)
        voice_mask[100:140] = True
        # Low-RMS unprobed vocal run >= 3.0s: 10.0-14.0s (hops 200..280, with a 2-hop silent micro-gap)
        voice_mask[200:238] = True
        voice_mask[240:280] = True

        merged_bursts = [
            {"start": 1.0, "end": 3.0, "peak_voc_rms": 0.08, "kind": "normal"},
            {"start": 5.0, "end": 7.0, "peak_voc_rms": 0.05, "kind": "normal"},
            {"start": 10.0, "end": 14.0, "peak_voc_rms": 0.020, "kind": "normal"},  # <0.035 RMS!
        ]
        gaps = ras.find_hybrid_micro_whisper_gaps(segs, voice_mask, merged_bursts)
        self.assertTrue(any(abs(gs - 5.0) <= 0.1 and abs(ge - 7.0) <= 0.1 for gs, ge in gaps), gaps)
        self.assertTrue(any(abs(gs - 10.0) <= 0.1 and abs(ge - 14.0) <= 0.1 for gs, ge in gaps), gaps)

    def test_run_micro_whisper_gap_fallback_recovers_and_verifies_remaining_subgaps(self):
        sr = 16000
        voc = np.full(sr * 15, 0.04, dtype=np.float32)
        raw = voc.copy()
        segs = [{"id": 1, "start": 0.5, "end": 2.0, "text": "前面一句"}]
        gaps = [(4.0, 9.0), (10.0, 12.0)]

        class FakeGapWhisper:
            def transcribe(self, _chunk, **kwargs):
                # Gap 1 (pad_s=3.85): return one valid speech at 0.20..1.20 (~4.05..5.05) + one hallucination
                if len(_chunk) > int(4.0 * sr):
                    return [
                        _make_fake_seg(0.20, 1.20, "快点过来"),
                        _make_fake_seg(1.50, 2.50, "感谢观看订阅"),
                    ], {}
                # Gap 2: empty -> entire 10.0..12.0 verified non-speech
                return [], {}

        recovered, verified_ns = ras.run_micro_whisper_gap_fallback(
            FakeGapWhisper(), segs, gaps, voc, raw, whisper_lang="zh", source_lang="zh", sr=sr
        )
        self.assertEqual(len(recovered), 1)
        self.assertEqual(recovered[0]["text"], "快点过来")
        self.assertEqual(recovered[0]["source"], "whisper_gap_fallback")
        # Remaining uncovered portion of gap 1 (5.05..9.0 = 3.95s) AND gap 2 (10.0..12.0) must both be certified
        self.assertGreaterEqual(len(verified_ns), 2)
        self.assertTrue(any(v["start"] >= 5.0 and v["end"] <= 9.05 and v["duration"] >= 3.5 for v in verified_ns), verified_ns)
        self.assertTrue(any(v["start"] == 10.0 and v["end"] == 12.0 for v in verified_ns), verified_ns)


class TestHybridPipelineExecution(unittest.TestCase):
    def test_ocr_primary_skips_whisper_on_zero_gaps_and_runs_diar(self):
        sr = 16000
        t = np.arange(sr * 4) / sr
        wave = (0.06 * np.sin(2 * np.pi * 600 * t)).astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            u1 = _make_unit(Path(td), "unit_01", wave, sr=sr)
            ocr_out = {
                "has_hardsub": True,
                "spans": [{"id": 1, "start": 0.5, "end": 2.0, "text": "麦乳精", "score": 0.99}],
            }
            fake_vm = np.zeros(80, dtype=bool)
            fake_vm[10:40] = True
            fake_bursts = [{"start": 0.5, "end": 2.0, "peak_voc_rms": 0.06, "kind": "normal"}]

            def fake_diar(segs, *_args, **_kwargs):
                out = [dict(s, speaker_cluster="SPK_01") for s in segs]
                return {"available": True, "segments": out}

            with mock.patch.dict(os.environ, {"AICN_CACHE_DIR": str(Path(td) / "gcache")}), \
                 mock.patch("ocr_hardsub.run_hardsub_ocr", return_value=ocr_out), \
                 mock.patch.object(ras, "decode_audio_16k", return_value=wave), \
                 mock.patch.object(ras, "_compute_unit_voice_mask_and_bursts", return_value=(fake_vm, fake_bursts)), \
                 mock.patch.object(ras, "load_whisper", side_effect=AssertionError("Whisper should NOT load when 0 gaps!")), \
                 mock.patch("speaker_diar.diarize_segments", side_effect=fake_diar):
                ras.run_units_asr_batch([(u1, "")], skip_waveform=True, mode="auto")

            segs = json.loads((Path(u1) / "data" / "01_asr_raw_segments.json").read_text(encoding="utf-8"))
            self.assertEqual(len(segs), 1)
            self.assertEqual(segs[0]["text"], "麦乳精")
            self.assertEqual(segs[0]["speaker_cluster"], "SPK_01")
            cache_meta = json.loads((Path(u1) / ".cache" / "stage1_asr_cache.json").read_text(encoding="utf-8"))
            self.assertEqual(cache_meta["mode"], "auto")
            self.assertEqual(cache_meta["effective_mode"], "ocr_hybrid")

    def test_no_hardsub_fallback_uses_batched_inference_pipeline(self):
        sr = 16000
        wave = np.full(sr * 3, 0.05, dtype=np.float32)
        seen_batch_calls = []

        class FakeWhisperModel:
            def transcribe(self, *_a, **_kw):
                return [], {}

        class FakeBatchedPipeline:
            def __init__(self, model):
                self.model = model

            def transcribe(self, _audio, **kwargs):
                seen_batch_calls.append(kwargs)
                return [_make_fake_seg(0.2, 1.5, "这是测试台词")], {}

        with tempfile.TemporaryDirectory() as td:
            out_json = str(Path(td) / "01_asr_raw_segments.json")
            with mock.patch("faster_whisper.WhisperModel", FakeWhisperModel), \
                 mock.patch("faster_whisper.BatchedInferencePipeline", FakeBatchedPipeline), \
                 mock.patch.object(ap, "get_gpu_info", return_value={"backend": "cuda", "vram_gb": 6.0, "cuda": True}), \
                 mock.patch.object(ap, "_cached_gpu_info", return_value={"backend": "cuda", "vram_gb": 6.0, "cuda": True}), \
                 mock.patch.object(ras, "run_multiband_pass2b_recovery", side_effect=lambda **kw: (kw["results"], {"recovered_total": 0})):
                res, _rep = ras._run_multipass_with_loaded_model(
                    t0=0.0,
                    model=FakeWhisperModel(),
                    raw_audio=wave,
                    voc_audio=wave,
                    pass1_audio=wave,
                    out_json=out_json,
                    source_lang="zh",
                    whisper_lang="zh",
                )

        self.assertEqual(len(seen_batch_calls), 1)
        self.assertEqual(seen_batch_calls[0]["batch_size"], 8)
        self.assertTrue(seen_batch_calls[0]["word_timestamps"])
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["text"], "这是测试台词")


class TestAicnRunSeriesPrepDryRun(unittest.TestCase):
    def test_run_series_prep_dry_run_auto_vs_whisper(self):
        with tempfile.TemporaryDirectory() as td:
            ws_root = Path(td) / "workspace"
            aicn_py = os.path.join(SCRIPTS, "aicn.py")
            r_init = subprocess.run(
                [sys.executable, aicn_py, "init-series", "--workspace-root", str(ws_root),
                 "--series-slug", "demo-s", "--title", "Demo", "--total-episodes", "20", "--rights", "own"],
                capture_output=True, text=True,
            )
            self.assertEqual(r_init.returncode, 0, r_init.stderr)
            hub = ws_root / "demo-s"
            for uname in ("unit_01", "unit_02"):
                u = hub / "units" / uname
                (u / "config").mkdir(parents=True, exist_ok=True)
                (u / ".cicd").mkdir(parents=True, exist_ok=True)
                (u / "config" / "project_config.json").write_text("{}", encoding="utf-8")
                cicd_gate.write_gate_token(
                    str(u), 0, "Stage 0", [{"id": "ok", "weight": 100, "passed": True, "detail": "ok"}], {}, []
                )

            r_auto = subprocess.run(
                [sys.executable, aicn_py, "run-series", "--hub", str(hub), "--phase", "prep", "--roi", "1280,156", "--dry-run"],
                capture_output=True, text=True,
            )
            self.assertEqual(r_auto.returncode, 0, r_auto.stderr)
            self.assertIn("asr_mode=auto", r_auto.stdout)
            self.assertIn("roi=1280,156", r_auto.stdout)
            self.assertIn("batch-separate(2)", r_auto.stdout)
            self.assertIn("batch-ocr(2)[CPU+NVDEC]", r_auto.stdout)
            self.assertIn("batch-asr(2)", r_auto.stdout)

            r_whisp = subprocess.run(
                [sys.executable, aicn_py, "run-series", "--hub", str(hub), "--phase", "prep", "--asr-mode", "whisper", "--dry-run"],
                capture_output=True, text=True,
            )
            self.assertEqual(r_whisp.returncode, 0, r_whisp.stderr)
            self.assertIn("asr_mode=whisper", r_whisp.stdout)
            self.assertIn("batch-separate(2)", r_whisp.stdout)
            self.assertNotIn("batch-ocr", r_whisp.stdout)
            self.assertIn("batch-asr(2)", r_whisp.stdout)


if __name__ == "__main__":
    unittest.main()
