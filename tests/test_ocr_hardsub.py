"""Unit tests for scripts/ocr_hardsub.py (v3.3.0)."""

import io
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..", "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import ocr_hardsub as oh  # noqa: E402


def _make_stroked_subtitle_frame(
    h: int = 80,
    w: int = 200,
    x0: int = 60,
    x1: int = 120,
    y0: int = 30,
    y1: int = 46,
) -> np.ndarray:
    """Create a synthetic BGR frame with a white stroke surrounded by a dark border."""
    img = np.full((h, w, 3), 120, dtype=np.uint8)
    # Dark border box
    cv2.rectangle(img, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), (20, 20, 20), thickness=-1)
    # Bright white fill inside
    cv2.rectangle(img, (x0, y0), (x1, y1), (245, 245, 245), thickness=-1)
    return img


class _FakePipeProc:
    def __init__(self, stdout_bytes: bytes, returncode: int = 0, stderr_bytes: bytes = b""):
        self.stdout = io.BytesIO(stdout_bytes)
        self.stderr = io.BytesIO(stderr_bytes)
        self.returncode = returncode

    def wait(self):
        return self.returncode


class TestOcrCacheAndKey(unittest.TestCase):
    def test_pure_content_sha256_cache_key_and_relocation(self):
        k1 = oh.ocr_cache_key("abc123", sample_fps=3.0, ocr_version="ocr-1.0")
        k2 = oh.ocr_cache_key("abc123", sample_fps=3.0, ocr_version="ocr-1.0")
        k3 = oh.ocr_cache_key("abc123", sample_fps=4.0, ocr_version="ocr-1.0")
        k4 = oh.ocr_cache_key("abc123", sample_fps=3.0, ocr_version="ocr-1.1")
        k5 = oh.ocr_cache_key("def456", sample_fps=3.0, ocr_version="ocr-1.0")
        self.assertEqual(k1, k2)
        self.assertEqual(len(k1), 24)
        self.assertNotEqual(k1, k3)
        self.assertNotEqual(k1, k4)
        self.assertNotEqual(k1, k5)

        with tempfile.TemporaryDirectory() as td:
            cache_dir = os.path.join(td, "cache")
            v1 = os.path.join(td, "dir_a", "ep1.mp4")
            v2 = os.path.join(td, "dir_b", "renamed_ep1.mp4")
            os.makedirs(os.path.dirname(v1), exist_ok=True)
            os.makedirs(os.path.dirname(v2), exist_ok=True)
            Path(v1).write_bytes(b"identical-video-bytes-0001")
            shutil.copy2(v1, v2)

            with mock.patch.dict(os.environ, {"AICN_CACHE_DIR": cache_dir}):
                with mock.patch("ocr_hardsub.probe_video_dims", return_value=(1080, 1920, 10.0)) as p_dims, \
                     mock.patch("ocr_hardsub.detect_hardsub_roi", return_value={"has_hardsub": False, "hits": 0, "samples": 24, "roi_y0": None, "roi_h": None, "med_text_h": 0.0, "elapsed_s": 0.1}) as p_roi, \
                     mock.patch("ocr_hardsub.extract_ocr_spans") as p_ext:
                    r1 = oh.run_hardsub_ocr(v1)
                    self.assertFalse(r1["cache_hit"])
                    self.assertFalse(r1["has_hardsub"])
                    self.assertEqual(p_dims.call_count, 1)
                    self.assertEqual(p_roi.call_count, 1)
                    self.assertEqual(p_ext.call_count, 0)

                    # Relocated identical file MUST hit cache (even for has_hardsub=False)
                    r2 = oh.run_hardsub_ocr(v2)
                    self.assertTrue(r2["cache_hit"])
                    self.assertFalse(r2["has_hardsub"])
                    self.assertEqual(p_dims.call_count, 1)
                    self.assertEqual(p_roi.call_count, 1)

                    # force=True bypasses cache read
                    r3 = oh.run_hardsub_ocr(v2, force=True)
                    self.assertFalse(r3["cache_hit"])
                    self.assertEqual(p_dims.call_count, 2)
                    self.assertEqual(p_roi.call_count, 2)

                    # Changed content misses cache
                    Path(v2).write_bytes(b"changed-video-bytes-9999")
                    r4 = oh.run_hardsub_ocr(v2)
                    self.assertFalse(r4["cache_hit"])
                    self.assertEqual(p_dims.call_count, 3)


class TestStrokeMaskAndIou(unittest.TestCase):
    def test_subtitle_stroke_mask_and_cloud_rejection(self):
        # Bright white cloud with NO dark outline -> must be 0 pixels
        cloud = np.full((80, 200, 3), 245, dtype=np.uint8)
        self.assertEqual(int(np.count_nonzero(oh.subtitle_stroke_mask(cloud))), 0)

        # White text with dark outline -> must detect stroke pixels
        sub = _make_stroked_subtitle_frame()
        mask = oh.subtitle_stroke_mask(sub)
        self.assertGreater(int(np.count_nonzero(mask)), 50)

    def test_mask_iou(self):
        empty = np.zeros((40, 40), dtype=np.uint8)
        self.assertEqual(oh.mask_iou(empty, empty), 1.0)

        m1 = np.zeros((40, 40), dtype=np.uint8)
        m1[10:20, 10:20] = 1
        m2 = np.zeros((40, 40), dtype=np.uint8)
        m2[10:20, 10:20] = 1
        self.assertAlmostEqual(oh.mask_iou(m1, m2), 1.0)

        m3 = np.zeros((40, 40), dtype=np.uint8)
        m3[25:35, 25:35] = 1
        self.assertAlmostEqual(oh.mask_iou(m1, m3), 0.0)


class TestCoalesceOcrSpans(unittest.TestCase):
    def test_exact_fuzzy_progressive_bounce_distinct_and_short(self):
        raw = [
            # Exact duplicate across small gap
            {"start": 0.0, "end": 0.5, "text": "麦乳精", "score": 0.90},
            {"start": 0.7, "end": 1.2, "text": "麦乳精", "score": 0.95},
            # Fuzzy similarity >= 0.82 (6/7 chars match -> 0.857)
            {"start": 2.0, "end": 2.5, "text": "我们一起回家吧", "score": 0.85},
            {"start": 2.6, "end": 3.1, "text": "我们一起回家啊", "score": 0.92},
            # Progressive word-by-word reveal
            {"start": 4.0, "end": 4.3, "text": "有话好", "score": 0.86},
            {"start": 4.3, "end": 5.0, "text": "有话好好说", "score": 0.94},
            # Trailing bounce/fade-out fragment
            {"start": 6.0, "end": 7.0, "text": "你人最好啦", "score": 0.95},
            {"start": 7.1, "end": 7.4, "text": "最好", "score": 0.84},
            # Distinct utterances must NOT merge
            {"start": 8.0, "end": 8.5, "text": "乖蛋", "score": 0.92},
            {"start": 8.55, "end": 9.0, "text": "嘿嘿", "score": 0.91},
            # Short low-score noise dropped vs short high-score kept
            {"start": 10.0, "end": 10.1, "text": "啊", "score": 0.70},
            {"start": 11.0, "end": 11.1, "text": "哥", "score": 0.93},
        ]
        out = oh.coalesce_ocr_spans(raw)
        texts = [s["text"] for s in out]
        self.assertEqual(
            texts,
            ["麦乳精", "我们一起回家啊", "有话好好说", "你人最好啦", "乖蛋", "嘿嘿", "哥"],
        )
        self.assertEqual([s["id"] for s in out], list(range(1, 8)))
        self.assertAlmostEqual(out[0]["end"], 1.2)
        self.assertAlmostEqual(out[2]["start"], 4.0)
        self.assertAlmostEqual(out[2]["end"], 5.0)
        self.assertAlmostEqual(out[3]["end"], 7.4)


class TestBuildRapidOcrAndDevice(unittest.TestCase):
    def test_resolve_ocr_device(self):
        self.assertEqual(oh.resolve_ocr_device("cpu", ["CUDAExecutionProvider", "CPUExecutionProvider"]), "cpu")
        self.assertEqual(oh.resolve_ocr_device("cuda", ["CUDAExecutionProvider", "CPUExecutionProvider"]), "cuda")
        with self.assertWarns(RuntimeWarning):
            self.assertEqual(oh.resolve_ocr_device("cuda", ["CPUExecutionProvider"]), "cpu")

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AICN_OCR_DEVICE", None)
            self.assertEqual(oh.resolve_ocr_device("auto", ["CUDAExecutionProvider", "CPUExecutionProvider"]), "cpu")
        with mock.patch.dict(os.environ, {"AICN_OCR_DEVICE": "cuda"}):
            self.assertEqual(oh.resolve_ocr_device("auto", ["CUDAExecutionProvider", "CPUExecutionProvider"]), "cuda")
            self.assertEqual(oh.resolve_ocr_device("auto", ["CPUExecutionProvider"]), "cpu")

    def test_build_rapidocr_kwargs_and_cuda_fallback(self):
        fake_cls = mock.MagicMock()
        with mock.patch.object(oh, "RapidOCR", fake_cls), \
             mock.patch("ocr_hardsub.resolve_ocr_device", return_value="cpu"):
            oh.build_rapidocr(ocr_device="auto")
            fake_cls.assert_called_once_with(
                det_limit_type="max",
                det_limit_side_len=640,
                use_cls=False,
                width_height_ratio=-1,
                intra_op_num_threads=2,
                inter_op_num_threads=1,
            )

        # CUDA requested -> init fails -> fallback to CPU kwargs
        fake_cls.reset_mock()
        fake_cls.side_effect = [RuntimeError("CUDA init error"), "cpu_engine"]
        with mock.patch.object(oh, "RapidOCR", fake_cls), \
             mock.patch("ocr_hardsub.resolve_ocr_device", return_value="cuda"), \
             mock.patch.object(oh.ap, "register_cuda_dll_dirs") as reg_mock:
            with self.assertWarns(RuntimeWarning):
                eng = oh.build_rapidocr(ocr_device="cuda")
            self.assertEqual(eng, "cpu_engine")
            reg_mock.assert_called_once()
            self.assertEqual(fake_cls.call_count, 2)
            self.assertTrue(fake_cls.call_args_list[0].kwargs["det_use_cuda"])
            self.assertNotIn("det_use_cuda", fake_cls.call_args_list[1].kwargs)


class TestExtractVisualRuns(unittest.TestCase):
    def test_nvdec_to_cpu_fallback_and_highest_stroke_rep_frame(self):
        # Video width=200 -> out_w=200; roi_h=80 -> out_h=80
        f0 = _make_stroked_subtitle_frame(h=80, w=200, x0=60, x1=105, y0=30, y1=46)  # partial fade-in (IoU >= 0.60 with f1)
        f1 = _make_stroked_subtitle_frame(h=80, w=200, x0=60, x1=120, y0=30, y1=46)  # full sub (higher stroke count)
        f2 = _make_stroked_subtitle_frame(h=80, w=200, x0=60, x1=120, y0=30, y1=46)  # identical full sub
        f3 = _make_stroked_subtitle_frame(h=80, w=200, x0=60, x1=120, y0=30, y1=46)  # identical full sub
        raw_stream = b"".join(f.tobytes() for f in (f0, f1, f2, f3))

        seen_cmds = []

        def fake_popen(cmd, stdout=None, stderr=None):
            seen_cmds.append(cmd)
            if "-hwaccel" in cmd:
                return _FakePipeProc(b"", returncode=1, stderr_bytes=b"nvdec unavailable")
            return _FakePipeProc(raw_stream, returncode=0)

        with mock.patch("ocr_hardsub._should_try_cuda_hwaccel", return_value=True), \
             mock.patch("ocr_hardsub.subprocess.Popen", side_effect=fake_popen):
            with self.assertWarns(RuntimeWarning):
                runs, stats = oh.extract_visual_runs(
                    "dummy.mp4", w=200, h=400, roi_y0=300, roi_h=80,
                    sample_fps=3.0, hwaccel="auto", min_pix=20, iou_thresh=0.60,
                )

        self.assertEqual(len(seen_cmds), 2)
        self.assertIn("-hwaccel", seen_cmds[0])
        self.assertNotIn("-hwaccel", seen_cmds[1])
        self.assertTrue(stats["hwaccel_fallback"])
        self.assertEqual(stats["hwaccel_used"], "cpu")
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["start_idx"], 0)
        self.assertEqual(runs[0]["end_idx"], 3)
        # f1, f2, f3 tie on highest stroke count; run center is 1.5 -> f1 or f2 (never fade-in f0!)
        self.assertIn(runs[0]["mid_idx"], (1, 2))
        self.assertNotEqual(runs[0]["mid_idx"], 0)

    def test_extract_ocr_spans_worker_cap_and_box_sort(self):
        runs = [
            {"start_idx": i * 6, "end_idx": i * 6 + 2, "mid_idx": i * 6 + 1, "mid_img": np.zeros((48, 200, 3), dtype=np.uint8)}
            for i in range(6)
        ]
        dec_stats = {
            "sample_fps": 3.0,
            "crop_size": "200x48",
            "total_frames_sampled": 18,
            "visual_runs_before_ocr": 6,
            "hwaccel_used": "cpu",
            "hwaccel_fallback": False,
            "decode_and_diff_s": 0.1,
        }
        factory_calls = 0

        def fake_factory():
            nonlocal factory_calls
            factory_calls += 1

            def _eng(_img):
                # Deliberately out-of-order boxes + one low-score noise box (< 0.65)
                return ([
                    ([[100, 22], [150, 22], [150, 38], [100, 38]], "世界", 0.90),
                    ([[20, 22], [70, 22], [70, 38], [20, 38]], "你好", 0.95),
                    ([[10, 5], [30, 5], [30, 15], [10, 15]], "噪", 0.40),
                ], 0.01)

            return _eng

        with mock.patch("ocr_hardsub.extract_visual_runs", return_value=(runs, dec_stats)):
            spans, stats = oh.extract_ocr_spans(
                "dummy.mp4", w=200, h=400, roi_y0=300, roi_h=80,
                max_workers=12, ocr_factory=fake_factory,
            )

        self.assertEqual(factory_calls, 4)
        self.assertEqual(stats["workers"], 4)
        self.assertEqual(len(spans), 6)
        self.assertEqual(spans[0]["text"], "你好世界")


class TestDetectHardsubRoi(unittest.TestCase):
    def test_positive_centered_subs_and_negative_corner_logo(self):
        dummy_frames = [np.zeros((140, 320, 3), dtype=np.uint8) for _ in range(8)]

        # Positive: centered bottom subtitles in all 8 samples
        centered_box = [[100, 80], [220, 80], [220, 105], [100, 105]]
        pos_ocr = mock.MagicMock(return_value=([(centered_box, "有话好好说", 0.96)], 0.01))
        with mock.patch("ocr_hardsub._sample_bottom_frames_pyav", return_value=dummy_frames):
            roi_pos = oh.detect_hardsub_roi("v.mp4", w=1080, h=1920, dur=30.0, ocr=pos_ocr, n_samples=8)
        self.assertTrue(roi_pos["has_hardsub"])
        self.assertEqual(roi_pos["hits"], 8)
        self.assertEqual(roi_pos["roi_h"] % 2, 0)
        self.assertGreaterEqual(roi_pos["roi_h"], 64)
        self.assertLessEqual(roi_pos["roi_y0"] + roi_pos["roi_h"], 1920)

        # Negative 1: corner-only logo outside 0.18..0.82 (cx ~ 0.08)
        corner_box = [[5, 10], [45, 10], [45, 30], [5, 30]]
        logo_ocr = mock.MagicMock(return_value=([(corner_box, "卫视高清", 0.98)], 0.01))
        with mock.patch("ocr_hardsub._sample_bottom_frames_pyav", return_value=dummy_frames):
            roi_logo = oh.detect_hardsub_roi("v.mp4", w=1080, h=1920, dur=30.0, ocr=logo_ocr, n_samples=8)
        self.assertFalse(roi_logo["has_hardsub"])
        self.assertEqual(roi_logo["hits"], 0)

        # Negative 2: no detections at all
        empty_ocr = mock.MagicMock(return_value=(None, 0.01))
        with mock.patch("ocr_hardsub._sample_bottom_frames_pyav", return_value=dummy_frames):
            roi_empty = oh.detect_hardsub_roi("v.mp4", w=1080, h=1920, dur=30.0, ocr=empty_ocr, n_samples=8)
        self.assertFalse(roi_empty["has_hardsub"])
        self.assertEqual(roi_empty["hits"], 0)


if __name__ == "__main__":
    unittest.main()
