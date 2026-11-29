"""TDD regression tests for AICN v3.2.0 root-cause fixes:
  1. Single-source version constants & zero Stage 1 key drift
  2. True content-fingerprint accelerated SHA-256 (zero stale-mtime trap, fast in-process cache)
  3. Complete dub cache key dependencies (TTS_ENGINE_TAG, RB_STRETCH_VERSION)
  4. Distortion-free voice_chain (interpolated soft-knee compressor, float64 SOS, zero 100 Hz zipper noise)
  5. Frequency-smoothed STFT gain masks (no 16 dB/bin brickwall cliffs)
  6. High-bitdepth premaster (PCM_24/FLOAT) + transparent soft-ceiling (no global volume collapse from 1 spike)
  7. Anti-distortion & post-master multi-band spectral gate (4x true peak, 0 clips, crest check)
  8. Unified Stage 1 multi-band voice_mask (high-formant female/child speech) + global waveform cache
"""

import hashlib
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.abspath(os.path.join(HERE, "..", "scripts"))
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import aicn  # noqa: E402
import aicn_audio as aa  # noqa: E402
import aicn_platform as ap  # noqa: E402
import analyze_voice_waveform as avw  # noqa: E402
import run_asr_and_scan as ras  # noqa: E402


class TestV32QualityAndCache(unittest.TestCase):
    def setUp(self):
        self._old_env = {k: os.environ.get(k) for k in ("AICN_CACHE_DIR", "AICN_LOCK_DIR", "AICN_SKIP_VRAM_PROBE")}

    def tearDown(self):
        for k, v in self._old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_01_version_constants_single_source_of_truth_no_stage1_key_drift(self):
        self.assertEqual(ap.ASR_PIPELINE_VERSION, ras.ASR_PIPELINE_VERSION)
        self.assertEqual(ap.WAVEFORM_CACHE_VERSION, avw.WAVEFORM_CACHE_VERSION)
        k_ap = ap.stage1_asr_key("src_sha_x", "voc_sha_y", "large-v3", "zh")
        k_ras = ras._stage1_asr_key("src_sha_x", "voc_sha_y", "large-v3", "zh")
        self.assertEqual(k_ap, k_ras, "aicn.py / aicn_platform and run_asr_and_scan MUST compute identical stage1_asr_key")

    def test_02_content_sha256_detects_same_size_same_mtime_edit_and_is_fast(self):
        with tempfile.TemporaryDirectory() as td:
            f1 = Path(td) / "media.bin"
            f1.write_bytes(b"A" * (64 * 1024))
            st0 = os.stat(f1)
            h1 = ap.content_sha256(f1, cache_dir=td)
            self.assertEqual(h1, hashlib.sha256(b"A" * (64 * 1024)).hexdigest())

            # Mutate bytes in-place with identical size and restored mtime_ns
            f1.write_bytes(b"B" * (64 * 1024))
            os.utime(f1, ns=(st0.st_atime_ns, st0.st_mtime_ns))
            h2 = ap.content_sha256(f1, cache_dir=td)
            real_h2 = hashlib.sha256(b"B" * (64 * 1024)).hexdigest()
            self.assertEqual(h2, real_h2, "content_sha256 must detect content change even if size+mtime_ns are unchanged")
            self.assertNotEqual(h1, h2)

            # 100 content-verified cached lookups in-process must be fast (< 80 ms vs ~155 ms SQLite reopen baseline)
            t0 = time.perf_counter()
            for _ in range(100):
                self.assertEqual(ap.content_sha256(f1, cache_dir=td), real_h2)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(elapsed_ms, 80.0, f"100 cached content_sha256 calls took {elapsed_ms:.1f} ms")

    def test_03_dub_cache_key_includes_tts_engine_and_rb_version(self):
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "02_bilingual_script.json"
            sp.write_text("[]", encoding="utf-8")
            c = dict(aa.DEFAULTS)
            k1 = aa._dub_cache_key(td, c, str(sp), 60.0)
            old_tts, old_rb = aa.TTS_ENGINE_TAG, aa.RB_STRETCH_VERSION
            try:
                aa.TTS_ENGINE_TAG = "other-tts-engine"
                k2 = aa._dub_cache_key(td, c, str(sp), 60.0)
                aa.TTS_ENGINE_TAG = old_tts
                aa.RB_STRETCH_VERSION = "other-rb-version"
                k3 = aa._dub_cache_key(td, c, str(sp), 60.0)
            finally:
                aa.TTS_ENGINE_TAG, aa.RB_STRETCH_VERSION = old_tts, old_rb
            self.assertNotEqual(k1, k2, "_dub_cache_key must depend on TTS_ENGINE_TAG")
            self.assertNotEqual(k1, k3, "_dub_cache_key must depend on RB_STRETCH_VERSION")

    def test_04_voice_chain_eliminates_100hz_zipper_sidebands(self):
        sr = aa.SR
        t = np.arange(sr, dtype=np.float32) / sr
        env = np.linspace(0.03, 0.65, sr, dtype=np.float32)
        tone = env * np.sin(2.0 * np.pi * 1000.0 * t)
        out = aa.voice_chain(tone)
        win = np.hanning(len(out))
        spec = np.abs(np.fft.rfft(out * win))
        freqs = np.fft.rfftfreq(len(out), 1.0 / sr)
        p_1k = spec[np.argmin(np.abs(freqs - 1000.0))]
        p_900 = spec[np.argmin(np.abs(freqs - 900.0))]
        p_1100 = spec[np.argmin(np.abs(freqs - 1100.0))]
        sb_lo_db = 20.0 * np.log10(p_900 / (p_1k + 1e-12) + 1e-12)
        sb_hi_db = 20.0 * np.log10(p_1100 / (p_1k + 1e-12) + 1e-12)
        self.assertLess(sb_lo_db, -70.0, f"100Hz zipper lower sideband too high: {sb_lo_db:.1f} dB")
        self.assertLess(sb_hi_db, -70.0, f"100Hz zipper upper sideband too high: {sb_hi_db:.1f} dB")

    def test_05_stft_band_gain_matrix_is_frequency_smoothed_no_brickwall_cliff(self):
        self.assertTrue(hasattr(aa, "_band_gain_to_bins"), "Expected smooth bin-interpolation helper _band_gain_to_bins")
        idx, _ = aa._band_indices()
        g = np.ones((len(idx), 10), dtype=np.float32)
        g[2:9, :] = 10.0 ** (-16.0 / 20.0)
        G_bins = aa._band_gain_to_bins(g)
        jumps_db = np.abs(np.diff(20.0 * np.log10(np.maximum(G_bins[:, 0], 1e-6))))
        self.assertLessEqual(float(jumps_db.max()), 3.5, f"Brickwall STFT gain cliff detected: {jumps_db.max():.2f} dB/bin")

    def test_06_cmd_mix_high_bitdepth_premaster_and_no_global_spike_collapse(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            os.environ["AICN_CACHE_DIR"] = os.path.join(td, "gcache")
            os.environ["AICN_LOCK_DIR"] = os.path.join(td, "locks")
            os.environ["AICN_SKIP_VRAM_PROBE"] = "1"
            for sub in ("data", "config", "media/stems", "media/audio", "source"):
                os.makedirs(os.path.join(td, sub), exist_ok=True)
            sr = aa.SR
            dur = 4.0
            n = int(dur * sr)
            t = np.arange(n, dtype=np.float32) / sr
            voc = (0.35 * np.sin(2 * np.pi * 800 * t)).astype(np.float32)
            acc = (0.12 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
            dub = np.zeros(n, dtype=np.float32)
            # Normal speech in [0.4..1.8s] and one isolated huge spike at t=3.2s
            dub[int(0.4 * sr):int(1.8 * sr)] = 0.16 * np.sin(2 * np.pi * 1000 * t[:int(1.4 * sr)])
            dub_with_spike = dub.copy()
            dub_with_spike[int(3.2 * sr):int(3.22 * sr)] = 0.95 * np.sin(2 * np.pi * 1000 * t[:int(0.02 * sr)])

            sf.write(os.path.join(td, "media/stems/vocals.wav"), np.stack([voc, voc], axis=1), sr)
            sf.write(os.path.join(td, "media/stems/accomp.wav"), np.stack([acc, acc], axis=1), sr)
            ap.atomic_write_json(os.path.join(td, "data/00_video_profile.json"), {"duration": dur, "localization_mode": "voice_dub"})

            sf.write(os.path.join(td, "media/audio/dub_voice_48k.wav"), dub, sr)
            aa.cmd_mix(td, dict(aa.cfg(td), _force=True))
            pre_p = os.path.join(td, "media/audio/premaster_48k.wav")
            info = sf.info(pre_p)
            self.assertIn(info.subtype, ("PCM_24", "FLOAT"), f"premaster_48k.wav should be PCM_24 or FLOAT, got {info.subtype}")
            pm_base, _ = sf.read(pre_p, dtype="float32")
            rms_base = float(np.sqrt(np.mean(pm_base[int(0.5 * sr):int(1.6 * sr)] ** 2)))

            sf.write(os.path.join(td, "media/audio/dub_voice_48k.wav"), dub_with_spike, sr)
            aa.cmd_mix(td, dict(aa.cfg(td), _force=True))
            pm_spike, _ = sf.read(pre_p, dtype="float32")
            self.assertLessEqual(float(np.max(np.abs(pm_spike))), 0.96)
            rms_spike = float(np.sqrt(np.mean(pm_spike[int(0.5 * sr):int(1.6 * sr)] ** 2)))
            drop_db = 20.0 * np.log10((rms_spike + 1e-12) / (rms_base + 1e-12))
            self.assertGreater(drop_db, -1.5, f"Single isolated spike collapsed normal speech passage by {drop_db:.2f} dB!")

    def test_07_anti_distortion_and_post_master_multiband_gate(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            os.environ["AICN_CACHE_DIR"] = os.path.join(td, "gcache")
            os.environ["AICN_LOCK_DIR"] = os.path.join(td, "locks")
            os.environ["AICN_SKIP_VRAM_PROBE"] = "1"
            for sub in ("data", "config", "media/stems", "media/audio", "media/tts_segments", "source"):
                os.makedirs(os.path.join(td, sub), exist_ok=True)
            sr = aa.SR
            dur = 3.0
            n = int(dur * sr)
            t = np.arange(n, dtype=np.float32) / sr
            voc = (0.25 * np.sin(2 * np.pi * 800 * t)).astype(np.float32)
            acc = (0.10 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
            dub = np.zeros(n, dtype=np.float32)
            dub[int(0.4 * sr):int(2.4 * sr)] = 0.25 * np.sin(2 * np.pi * 1000 * t[:int(2.0 * sr)])
            Path(td, "source/master_source.mp4").write_bytes(b"src-bytes")
            sf.write(os.path.join(td, "media/stems/vocals.wav"), np.stack([voc, voc], axis=1), sr)
            sf.write(os.path.join(td, "media/stems/accomp.wav"), np.stack([acc, acc], axis=1), sr)
            ap.atomic_write_json(os.path.join(td, "media/stems/stems.json"), {
                "key": ap.stems_key(ap.content_sha256(os.path.join(td, "source/master_source.mp4")), "htdemucs", aa.STEMS_VERSION)
            })
            sf.write(os.path.join(td, "media/audio/dub_voice_48k.wav"), dub, sr)
            sf.write(os.path.join(td, "media/tts_segments/utt_0000.wav"), dub[int(0.4 * sr):int(2.4 * sr)], sr)
            ap.atomic_write_json(os.path.join(td, "data/00_video_profile.json"), {"duration": dur, "localization_mode": "voice_dub"})
            ap.atomic_write_json(os.path.join(td, "data/02_bilingual_script.json"), [
                {"id": 0, "start": 0.4, "end": 2.4, "speaker": "F1", "zh_text": "你好", "sub_text": "Xin chào", "tts_text": "Xin chào"}
            ])
            ap.atomic_write_json(os.path.join(td, "data/03_aligned_subtitles.json"), [
                {"id": 0, "slot_start": 0.4, "slot_end": 2.4, "speech_start": 0.4, "speech_end": 2.4}
            ])
            ap.atomic_write_json(os.path.join(td, "data/03_dub_sentences.json"), [{
                "utterance_id": 0, "utterance_wav": "media/tts_segments/utt_0000.wav",
                "script_start": 0.4, "speech_start": 0.4, "speech_end": 2.4, "tempo": 1.0,
                "required_tempo": 1.0, "cap_tempo": 1.28, "overflow_s": 0.0, "runt": False,
            }])
            c = aa.cfg(td)
            aa.cmd_mix(td, c)
            aa.cmd_master(td, c)
            checks = {x["id"]: x for x in aa._run_audio_checks(td, c)}
            self.assertIn("audio_clean_no_clip", checks, "Stage 3 checks must include audio_clean_no_clip anti-distortion gate")
            self.assertTrue(checks["audio_clean_no_clip"]["passed"], checks["audio_clean_no_clip"])
            # Now overwrite master with hard-clipped square wave and confirm anti-distortion gate FAILS
            clipped = np.clip(np.sin(2 * np.pi * 440 * t) * 5.0, -1.0, 1.0).astype(np.float32)
            sf.write(os.path.join(td, "media/master_audio_48k.wav"), np.stack([clipped, clipped], axis=1), sr, subtype="PCM_24")
            checks_bad = {x["id"]: x for x in aa._run_audio_checks(td, c)}
            self.assertFalse(checks_bad["audio_clean_no_clip"]["passed"], "Hard-clipped audio MUST fail audio_clean_no_clip")

    def test_08_stage1_multiband_voice_mask_high_formant_and_global_waveform_cache(self):
        sr16 = 16000
        t16 = np.arange(sr16 * 6, dtype=np.float32) / sr16
        mod = 0.5 * (1.0 + np.sin(2 * np.pi * 4.0 * t16))
        v_hi = np.zeros_like(t16)
        sel = (t16 >= 1.0) & (t16 <= 3.0)
        v_hi[sel] = (0.08 * mod[sel] * (0.4 * np.sin(2 * np.pi * 520 * t16[sel]) + 0.8 * np.sin(2 * np.pi * 2900 * t16[sel]))).astype(np.float32)
        vmask, bursts = avw.compute_voice_mask_and_bursts(v_hi, v_hi, raw_tel_arr=v_hi, raw_arr=v_hi, sr=sr16)
        self.assertGreaterEqual(int(vmask.sum()), 20, f"High-formant speech missed by voice_mask: only {int(vmask.sum())} hops")

        # Verify global waveform cache survives unit recreation
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            gcache = os.path.join(td, "gcache")
            os.environ["AICN_CACHE_DIR"] = gcache
            ws1 = os.path.join(td, "u1")
            ws2 = os.path.join(td, "u2")
            for ws in (ws1, ws2):
                for sub in ("data", "media/stems", "source"):
                    os.makedirs(os.path.join(ws, sub), exist_ok=True)
                sf.write(os.path.join(ws, "media/source_audio.wav"), v_hi, sr16)
                sf.write(os.path.join(ws, "media/stems/vocals.wav"), v_hi, sr16)
                ap.atomic_write_json(os.path.join(ws, "data/00_video_profile.json"), {"duration": 6.0})
                ap.atomic_write_json(os.path.join(ws, "data/01_asr_raw_segments.json"), [
                    {"id": 1, "start": 1.0, "end": 3.0, "text": "你好啊"}
                ])
            avw.analyze_waveform_and_clauses(ws1)
            wf_cache_dir = os.path.join(gcache, "waveform")
            self.assertTrue(os.path.isdir(wf_cache_dir) and bool(os.listdir(wf_cache_dir)), "Waveform features must be stored in global_cache/waveform/")
            with mock.patch.object(avw, "decode_audio_16k", side_effect=AssertionError("Should hit global waveform cache without ffmpeg decode!")):
                avw.analyze_waveform_and_clauses(ws2)


if __name__ == "__main__":
    unittest.main()
