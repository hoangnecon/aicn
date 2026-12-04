"""Unit tests for scripts/speaker_diar.py (v3.3.0)."""

import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..", "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import speaker_diar as sd  # noqa: E402


def _unit_vec(dim: int, idx: int, noise: float = 0.0) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[idx] = 1.0
    if noise:
        v[(idx + 1) % dim] = noise
    return v / max(1e-6, float(np.linalg.norm(v)))


class _FakeHttpResp:
    def __init__(self, payload: bytes):
        self._bio = io.BytesIO(payload)

    def read(self, n: int = -1) -> bytes:
        return self._bio.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class TestDiarGracefulFallbackAndModel(unittest.TestCase):
    def test_graceful_fallback_when_sherpa_or_model_missing(self):
        segs = [{"id": 1, "start": 0.0, "end": 1.5, "text": "你好"}]
        voc = np.zeros(32000, dtype=np.float32)

        # Case 1: sherpa_onnx is None
        with mock.patch.object(sd, "sherpa_onnx", None):
            res = sd.diarize_segments(segs, voc, allow_download=False)
        self.assertFalse(res["available"])
        self.assertEqual(res["segments"][0]["speaker_cluster"], "SPK_UNK")
        self.assertNotIn("speaker_cluster", segs[0])

        # Case 2: model unavailable and allow_download=False
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(os.environ, {"AICN_CACHE_DIR": td, "AICN_CAMPP_MODEL": ""}):
                with mock.patch("speaker_diar.Path.home", return_value=Path(td) / "home"):
                    self.assertFalse(sd.is_diar_available(allow_download=False))
                    res2 = sd.diarize_segments(segs, voc, allow_download=False)
        self.assertFalse(res2["available"])
        self.assertEqual(res2["segments"][0]["speaker_cluster"], "SPK_UNK")

    def test_ensure_campplus_model_env_cache_and_atomic_mirror_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            env_m = Path(td) / "env_model.onnx"
            env_m.write_bytes(b"X" * 2048)

            # 1. Env override
            with mock.patch.dict(os.environ, {"AICN_CAMPP_MODEL": str(env_m)}):
                got = sd.ensure_campplus_model(allow_download=False, min_bytes=1024)
            self.assertEqual(Path(got), env_m)

            # 2. Cache hit
            cache_dir = Path(td) / "cache"
            cached_m = cache_dir / "models" / "campplus_zh_en.onnx"
            cached_m.parent.mkdir(parents=True, exist_ok=True)
            cached_m.write_bytes(b"C" * 2048)
            with mock.patch.dict(os.environ, {"AICN_CACHE_DIR": str(cache_dir), "AICN_CAMPP_MODEL": ""}):
                got_c = sd.ensure_campplus_model(allow_download=False, min_bytes=1024)
            self.assertEqual(Path(got_c), cached_m)

            # 3. Atomic download rejecting tiny HTML on mirror 1, succeeding on mirror 2
            cache_dir2 = Path(td) / "cache2"
            seen_urls = []

            def fake_urlopen(req, timeout=60):
                seen_urls.append(req.full_url)
                if len(seen_urls) == 1:
                    return _FakeHttpResp(b"<html>404 Not Found</html>")
                return _FakeHttpResp(b"ONNX" * 512)

            with mock.patch.dict(os.environ, {"AICN_CACHE_DIR": str(cache_dir2), "AICN_CAMPP_MODEL": ""}), \
                 mock.patch("speaker_diar.Path.home", return_value=Path(td) / "nohome"), \
                 mock.patch("speaker_diar.urllib.request.urlopen", side_effect=fake_urlopen):
                with self.assertWarns(RuntimeWarning):
                    got_dl = sd.ensure_campplus_model(allow_download=True, min_bytes=1024)

            self.assertEqual(len(seen_urls), 2)
            self.assertIsNotNone(got_dl)
            self.assertTrue(Path(got_dl).is_file())
            self.assertEqual(Path(got_dl).read_bytes(), b"ONNX" * 512)


class TestExtractSpeakerEmbeddings(unittest.TestCase):
    def test_worker_cap_short_padding_ultrashort_skip_and_l2_norm(self):
        sr = 16000
        voc = np.full(sr * 10, 0.05, dtype=np.float32)
        segs = [
            {"id": 1, "start": 1.0, "end": 1.08},   # 0.08s (<0.15s) -> skipped
            {"id": 2, "start": 2.0, "end": 2.30},   # 0.30s (<0.45s) -> padded to 0.50s (8000 samples)
            {"id": 3, "start": 3.0, "end": 4.20},   # 1.20s -> normal
            {"id": 4, "start": 4.5, "end": 5.50},
            {"id": 5, "start": 6.0, "end": 7.00},
            {"id": 6, "start": 7.5, "end": 8.50},
        ]

        accepted_lengths = []
        factory_calls = 0

        class FakeStream:
            def __init__(self):
                self.samples = 0

            def accept_waveform(self, _sr, chunk):
                self.samples = len(chunk)
                accepted_lengths.append(len(chunk))

            def input_finished(self):
                pass

        class FakeExtractor:
            dim = 8

            def create_stream(self):
                return FakeStream()

            def is_ready(self, _st):
                return True

            def compute(self, _st):
                return np.array([3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

        def fake_factory():
            nonlocal factory_calls
            factory_calls += 1
            return FakeExtractor()

        embs, valid, stats = sd.extract_speaker_embeddings(
            segs, voc, sr=sr, max_workers=12, num_threads=2, extractor_factory=fake_factory
        )

        self.assertEqual(factory_calls, 4)
        self.assertEqual(stats["workers"], 4)
        self.assertFalse(valid[0])
        self.assertTrue(all(valid[1:]))
        # Seg 2 was 0.30s (4800 samples) -> padded to 0.50s (8000 samples)
        self.assertIn(8000, accepted_lengths)
        # L2 normalized
        self.assertAlmostEqual(float(np.linalg.norm(embs[1])), 1.0, places=5)
        self.assertAlmostEqual(float(embs[1][0]), 0.6, places=5)
        self.assertAlmostEqual(float(embs[1][1]), 0.8, places=5)


class TestClusterSpeakersTwoStage(unittest.TestCase):
    def test_three_speakers_plus_short_assignment_and_outlier(self):
        sr = 16000
        voc = np.full(sr * 30, 0.08, dtype=np.float32)
        dim = 16
        segs = []
        embs = []
        valid = []

        # SPK_01: 4 core cues
        for i in range(4):
            segs.append({"id": len(segs) + 1, "start": i * 2.0, "end": i * 2.0 + 1.2})
            embs.append(_unit_vec(dim, 0, noise=0.02 * i))
            valid.append(True)
        # SPK_02: 3 core cues
        for i in range(3):
            t = 10.0 + i * 2.0
            segs.append({"id": len(segs) + 1, "start": t, "end": t + 1.1})
            embs.append(_unit_vec(dim, 4, noise=0.02 * i))
            valid.append(True)
        # SPK_03: 3 core cues
        for i in range(3):
            t = 18.0 + i * 2.0
            segs.append({"id": len(segs) + 1, "start": t, "end": t + 1.0})
            embs.append(_unit_vec(dim, 8, noise=0.02 * i))
            valid.append(True)
        # Short cue matching SPK_02
        segs.append({"id": len(segs) + 1, "start": 25.0, "end": 25.4})
        embs.append(_unit_vec(dim, 4, noise=0.05))
        valid.append(True)
        # Outlier matching nothing (orthogonal)
        segs.append({"id": len(segs) + 1, "start": 26.0, "end": 26.4})
        embs.append(_unit_vec(dim, 14))
        valid.append(True)

        emb_mat = np.stack(embs, axis=0)
        labels, centroids, meta = sd.cluster_speakers_two_stage(segs, emb_mat, valid, voc, sr=sr)

        self.assertEqual(len(centroids), 3)
        self.assertEqual(len(set(labels[:4])), 1)
        self.assertEqual(len(set(labels[4:7])), 1)
        self.assertEqual(len(set(labels[7:10])), 1)
        self.assertEqual(len({labels[0], labels[4], labels[7]}), 3)
        self.assertEqual(labels[10], labels[4])
        self.assertEqual(labels[11], "SPK_UNK")
        self.assertEqual(meta[labels[0]]["core_count"], 4)

    def test_zero_and_one_core_edge_cases(self):
        sr = 16000
        voc = np.full(sr * 5, 0.08, dtype=np.float32)
        dim = 8

        # 0 core cues (all short < 0.85s) -> all SPK_UNK
        segs0 = [{"id": 1, "start": 0.0, "end": 0.5}, {"id": 2, "start": 1.0, "end": 1.5}]
        embs0 = np.stack([_unit_vec(dim, 0), _unit_vec(dim, 0)], axis=0)
        lbls0, c0, m0 = sd.cluster_speakers_two_stage(segs0, embs0, [True, True], voc, sr=sr)
        self.assertEqual(lbls0, ["SPK_UNK", "SPK_UNK"])
        self.assertEqual(c0, {})
        self.assertEqual(m0, {})

        # 1 core cue + 1 matching short cue -> must NOT crash AgglomerativeClustering
        segs1 = [{"id": 1, "start": 0.0, "end": 1.2}, {"id": 2, "start": 2.0, "end": 2.5}]
        embs1 = np.stack([_unit_vec(dim, 2), _unit_vec(dim, 2)], axis=0)
        lbls1, c1, m1 = sd.cluster_speakers_two_stage(segs1, embs1, [True, True], voc, sr=sr)
        self.assertEqual(lbls1, ["SPK_01", "SPK_01"])
        self.assertIn("SPK_01", c1)
        self.assertEqual(m1["SPK_01"]["core_count"], 1)
        self.assertEqual(m1["SPK_01"]["total_count"], 2)


class TestSeriesSpeakerBank(unittest.TestCase):
    def test_cross_unit_consistency_preserve_name_and_idempotent_rerun(self):
        dim = 16
        v_a = _unit_vec(dim, 0)
        v_b = _unit_vec(dim, 5)
        v_c = _unit_vec(dim, 10)

        with tempfile.TemporaryDirectory() as td:
            bank_path = os.path.join(td, "config", "series_speaker_bank.json")

            # Unit 1: A is SPK_01, B is SPK_02; singleton D (core_count=1) must NOT pollute bank
            v_d = _unit_vec(dim, 14)
            u1_lbls, u1_cents, u1_map, _ = sd.reconcile_with_series_bank(
                labels=["SPK_01", "SPK_01", "SPK_02", "SPK_02", "SPK_03"],
                centroids={"SPK_01": v_a, "SPK_02": v_b, "SPK_03": v_d},
                cluster_meta={"SPK_01": {"core_count": 5}, "SPK_02": {"core_count": 3}, "SPK_03": {"core_count": 1}},
                bank_path=bank_path,
                unit_id="unit_01",
            )
            self.assertEqual(u1_lbls, ["SPK_01", "SPK_01", "SPK_02", "SPK_02", "SPK_UNK"])
            self.assertEqual(u1_map, {"SPK_01": "SPK_01", "SPK_02": "SPK_02", "SPK_03": "SPK_UNK"})

            # User names SPK_01 and SPK_02 in the bank
            bank_obj = json.loads(Path(bank_path).read_text(encoding="utf-8"))
            bank_obj["speakers"]["SPK_01"]["character_name"] = "Hong Mei"
            bank_obj["speakers"]["SPK_02"]["character_name"] = "Mao Dan"
            Path(bank_path).write_text(json.dumps(bank_obj, indent=2), encoding="utf-8")

            # Unit 2: frequency order FLIPS (B is local SPK_01, C is local SPK_02, A is local SPK_03)
            u2_lbls, _u2_c, u2_map, _ = sd.reconcile_with_series_bank(
                labels=["SPK_01", "SPK_02", "SPK_03"],
                centroids={"SPK_01": v_b, "SPK_02": v_c, "SPK_03": v_a},
                cluster_meta={
                    "SPK_01": {"core_count": 6},
                    "SPK_02": {"core_count": 4},
                    "SPK_03": {"core_count": 2},
                },
                bank_path=bank_path,
                unit_id="unit_02",
            )
            self.assertEqual(u2_map["SPK_01"], "SPK_02")  # B stays SPK_02
            self.assertEqual(u2_map["SPK_03"], "SPK_01")  # A stays SPK_01
            self.assertEqual(u2_map["SPK_02"], "SPK_03")  # new C gets SPK_03
            self.assertEqual(u2_lbls, ["SPK_02", "SPK_03", "SPK_01"])

            bank_after_u2 = json.loads(Path(bank_path).read_text(encoding="utf-8"))
            self.assertEqual(bank_after_u2["speakers"]["SPK_01"]["character_name"], "Hong Mei")
            self.assertEqual(bank_after_u2["speakers"]["SPK_02"]["character_name"], "Mao Dan")
            self.assertEqual(len(bank_after_u2["speakers"]), 3)

            # Re-run Unit 1 -> 100% idempotent!
            u1_rerun_lbls, _, u1_rerun_map, _ = sd.reconcile_with_series_bank(
                labels=["SPK_01", "SPK_01", "SPK_02", "SPK_02", "SPK_03"],
                centroids={"SPK_01": v_a, "SPK_02": v_b, "SPK_03": v_d},
                cluster_meta={"SPK_01": {"core_count": 5}, "SPK_02": {"core_count": 3}, "SPK_03": {"core_count": 1}},
                bank_path=bank_path,
                unit_id="unit_01",
            )
            self.assertEqual(u1_rerun_lbls, u1_lbls)
            self.assertEqual(u1_rerun_map, u1_map)
            bank_after_rerun = json.loads(Path(bank_path).read_text(encoding="utf-8"))
            self.assertEqual(bank_after_rerun, bank_after_u2)

    def test_resolve_series_bank_path_relocation_precedence(self):
        with tempfile.TemporaryDirectory() as td:
            hub = Path(td) / "series_hub"
            ws = hub / "units" / "unit_01"
            (ws / "config").mkdir(parents=True, exist_ok=True)
            stale_abs = str(Path(td) / "nonexistent_old_machine_path")
            (ws / "config" / "project_config.json").write_text(
                json.dumps({"series_hub_dir": stale_abs, "series_hub_rel": "../.."}),
                encoding="utf-8",
            )
            resolved = sd.resolve_series_bank_path(workspace=ws)
            expected = str((hub / "config" / "series_speaker_bank.json").resolve())
            self.assertEqual(Path(resolved).resolve(), Path(expected))


class TestSpeakerPortraits(unittest.TestCase):
    def test_select_cleanest_frames_and_render_speaker_portraits(self):
        sr = 16000
        voc = np.full(sr * 20, 0.06, dtype=np.float32)
        dim = 8
        segs = [
            {"id": 1, "start": 1.0, "end": 2.5, "text": "第一句"},
            {"id": 2, "start": 2.8, "end": 4.0, "text": "太近了"},   # within 3.0s of seg 1
            {"id": 3, "start": 6.0, "end": 7.5, "text": "第三句"},   # well spaced
            {"id": 4, "start": 11.0, "end": 12.5, "text": "第四句"}, # well spaced
            {"id": 5, "start": 15.0, "end": 16.5, "text": "另一位"},
        ]
        labels = ["SPK_01", "SPK_01", "SPK_01", "SPK_01", "SPK_02"]
        embs = np.stack([
            _unit_vec(dim, 0),
            _unit_vec(dim, 0, noise=0.1),
            _unit_vec(dim, 0),
            _unit_vec(dim, 0),
            _unit_vec(dim, 3),
        ], axis=0)
        centroids = {"SPK_01": _unit_vec(dim, 0), "SPK_02": _unit_vec(dim, 3)}
        picks = sd.select_cleanest_frames_for_speakers(
            segs, labels, embs, [True] * 5, centroids, voc, sr=sr,
            frames_per_speaker=3, min_spacing_s=3.0,
        )
        self.assertEqual(len(picks["SPK_01"]), 3)
        self.assertEqual([p["seg_id"] for p in picks["SPK_01"]], [1, 3, 4])
        self.assertEqual(len(picks["SPK_02"]), 1)

        with tempfile.TemporaryDirectory() as td:
            out_jpg = os.path.join(td, "frames", "audit", "speaker_portraits.jpg")

            def fake_frame_extractor(_vp, ts):
                arr = np.zeros((120, 180, 3), dtype=np.uint8)
                arr[:, :, 1] = int((ts * 10) % 255)
                return arr

            info = sd.render_speaker_portraits(
                "dummy.mp4",
                picks,
                out_jpg,
                thumb_w=180,
                thumb_h=120,
                frame_extractor=fake_frame_extractor,
                speaker_names={"SPK_01": "Hong Mei"},
            )
            self.assertTrue(os.path.isfile(out_jpg))
            self.assertEqual(info["speakers_rendered"], 2)
            self.assertEqual(info["total_frames"], 4)
            with Image.open(out_jpg) as im:
                self.assertEqual(im.format, "JPEG")
                self.assertEqual((im.width, im.height), (info["width"], info["height"]))

    def test_diarize_segments_skips_portraits_gracefully_when_pillow_missing(self):
        sr = 16000
        voc = np.full(sr * 3, 0.06, dtype=np.float32)
        segs = [{"id": 1, "start": 0.2, "end": 1.5, "text": "你好"}]
        with tempfile.TemporaryDirectory() as td:
            vid = Path(td) / "v.mp4"
            vid.write_bytes(b"fake")
            out_jpg = Path(td) / "portraits.jpg"
            with mock.patch.object(sd, "Image", None), \
                 mock.patch.object(sd, "sherpa_onnx", object()), \
                 mock.patch.object(sd, "AgglomerativeClustering", object()), \
                 mock.patch("speaker_diar.ensure_campplus_model", return_value="fake.onnx"), \
                 mock.patch("speaker_diar.extract_speaker_embeddings", return_value=(_unit_vec(8, 0)[None, :], [True], {"valid_count": 1})), \
                 mock.patch("speaker_diar.cluster_speakers_two_stage", return_value=(["SPK_01"], {"SPK_01": _unit_vec(8, 0)}, {"SPK_01": {"core_count": 1}})):
                with self.assertWarns(RuntimeWarning):
                    res = sd.diarize_segments(
                        segs, voc, video_path=str(vid), portraits_path=str(out_jpg), allow_download=False
                    )
            self.assertTrue(res["available"])
            self.assertIsNone(res["portraits"])
            self.assertFalse(out_jpg.exists())


if __name__ == "__main__":
    unittest.main()
