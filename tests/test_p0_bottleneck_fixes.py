"""Unit tests for the 4 P0 Bottleneck Fixes (v3.3.0)."""

import gc
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCRIPTS = os.path.join(ROOT, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import aicn_audio as aa  # noqa: E402
import aicn_platform as ap  # noqa: E402
import init_workspace as iw  # noqa: E402
import validate_bilingual_script as vbs  # noqa: E402

NODE_BIN = ap.find_tool("node")
HG_TOOL = os.path.join(SCRIPTS, "hg_tool.cjs")


def _make_video(path: Path, width: int, height: int, dur_s: float = 2.0, fps: int = 24) -> None:
    ff = ap.find_tool("ffmpeg")
    subprocess.run([
        ff, "-v", "error", "-y",
        "-f", "lavfi", "-i", f"color=c=blue:s={width}x{height}:d={dur_s}:r={fps}",
        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={dur_s}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ac", "2", "-ar", "48000",
        str(path),
    ], check=True)


class TestInitWorkspaceTargetResolution(unittest.TestCase):
    def test_unit1_locks_target_resolution_preserving_fps_and_unit2_normalizes(self):
        with tempfile.TemporaryDirectory() as td:
            ws_root = Path(td) / "workspace"
            hub = ws_root / "my-series"
            (hub / "config").mkdir(parents=True)
            (hub / "config" / "series_config.json").write_text(
                json.dumps({"series_slug": "my-series", "target_fps": 24, "voice": "Trúc Ly"}),
                encoding="utf-8",
            )

            v1 = Path(td) / "ep_u1.mp4"
            v2 = Path(td) / "ep_u2.mp4"
            _make_video(v1, width=480, height=270, dur_s=2.0, fps=24)
            _make_video(v2, width=320, height=240, dur_s=2.0, fps=24)

            # Unit 1 -> locks target_resolution=[480, 270] and preserves target_fps & voice
            r1 = subprocess.run([
                sys.executable, os.path.join(SCRIPTS, "init_workspace.py"),
                "--workspace-root", str(ws_root),
                "--series-slug", "my-series",
                "--unit-slug", "unit_01",
                "--topology", "series_episodic",
                "--video", str(v1),
            ], capture_output=True, text=True)
            self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
            self.assertIn("Locked series-wide target_resolution=[480, 270]", r1.stdout)

            scfg1 = json.loads((hub / "config" / "series_config.json").read_text(encoding="utf-8"))
            self.assertEqual(scfg1["target_resolution"], [480, 270])
            self.assertEqual(scfg1["target_fps"], 24)
            self.assertEqual(scfg1["voice"], "Trúc Ly")

            # Unit 2 with 320x240 -> automatically normalized at Stage 0 to 480x270 without overwriting lock!
            r2 = subprocess.run([
                sys.executable, os.path.join(SCRIPTS, "init_workspace.py"),
                "--workspace-root", str(ws_root),
                "--series-slug", "my-series",
                "--unit-slug", "unit_02",
                "--topology", "series_episodic",
                "--video", str(v2),
            ], capture_output=True, text=True)
            self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
            prof2 = json.loads((hub / "units" / "unit_02" / "data" / "00_video_profile.json").read_text(encoding="utf-8"))
            self.assertEqual((prof2["width"], prof2["height"]), (480, 270))

            scfg2 = json.loads((hub / "config" / "series_config.json").read_text(encoding="utf-8"))
            self.assertEqual(scfg2["target_resolution"], [480, 270])
            self.assertEqual(scfg2["target_fps"], 24)

    def test_unit1_locks_modal_target_fps_and_unit2_normalizes_fps(self):
        # Direct unit tests on compute_modal_fps
        self.assertEqual(iw.compute_modal_fps([{"fps": 24.0}, {"fps": 24.0}, {"fps": 25.0}], fallback_fps=25.0), 24)
        self.assertEqual(iw.compute_modal_fps([{"fps": 24.0}, {"fps": 25.0}], fallback_fps=25.0), 25)
        self.assertAlmostEqual(iw.compute_modal_fps([{"fps": 23.976}], fallback_fps=23.976), 23.976, places=3)

        with tempfile.TemporaryDirectory() as td:
            ws_root = Path(td) / "workspace"
            hub = ws_root / "fps-series"
            (hub / "config").mkdir(parents=True)
            (hub / "config" / "series_config.json").write_text(
                json.dumps({"series_slug": "fps-series", "voice": "Trúc Ly"}),
                encoding="utf-8",
            )

            ep_dir = Path(td) / "u1_eps"
            ep_dir.mkdir()
            _make_video(ep_dir / "ep01.mp4", width=320, height=240, dur_s=1.5, fps=24)
            _make_video(ep_dir / "ep02.mp4", width=320, height=240, dur_s=1.5, fps=24)
            _make_video(ep_dir / "ep03.mp4", width=320, height=240, dur_s=1.5, fps=25)

            r1 = subprocess.run([
                sys.executable, os.path.join(SCRIPTS, "init_workspace.py"),
                "--workspace-root", str(ws_root),
                "--series-slug", "fps-series",
                "--unit-slug", "unit_01",
                "--topology", "series_episodic",
                "--episodes-dir", str(ep_dir),
            ], capture_output=True, text=True)
            self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
            self.assertIn("Locked series-wide target_resolution=[320, 240]", r1.stdout)
            self.assertIn("Locked series-wide target_fps=24", r1.stdout)

            scfg1 = json.loads((hub / "config" / "series_config.json").read_text(encoding="utf-8"))
            self.assertEqual(scfg1["target_fps"], 24)
            self.assertEqual(scfg1["target_resolution"], [320, 240])
            self.assertEqual(scfg1["voice"], "Trúc Ly")

            # Unit 2 with 25fps -> automatically normalized at Stage 0 to 24fps without overwriting lock
            v2 = Path(td) / "u2_25fps.mp4"
            _make_video(v2, width=320, height=240, dur_s=1.5, fps=25)
            r2 = subprocess.run([
                sys.executable, os.path.join(SCRIPTS, "init_workspace.py"),
                "--workspace-root", str(ws_root),
                "--series-slug", "fps-series",
                "--unit-slug", "unit_02",
                "--topology", "series_episodic",
                "--video", str(v2),
            ], capture_output=True, text=True)
            self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
            prof2 = json.loads((hub / "units" / "unit_02" / "data" / "00_video_profile.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(prof2["r_fps"], 24.0, delta=0.1)

            scfg2 = json.loads((hub / "config" / "series_config.json").read_text(encoding="utf-8"))
            self.assertEqual(scfg2["target_fps"], 24)


class TestWarmSingleVieNeuAndGcHygiene(unittest.TestCase):
    def test_batch_all_initializes_vieneu_once_emits_ready_markers_and_runs_gc(self):
        sr = aa.SR
        init_calls = []

        class _FakeWarmTTS:
            def infer_batch(self, texts, voice, temperature, top_k, batch_size):
                return [np.full(int(0.4 * sr), 0.1, dtype=np.float32) for _ in texts]

        def fake_tts_init(threads=0, device="auto", max_batch_size=16):
            init_calls.append((device, max_batch_size))
            aa._TTS = _FakeWarmTTS()

        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td) / "gcache"
            units = []
            for idx in range(1, 4):
                u = Path(td) / f"unit_0{idx}"
                for sub in ("data", "config", "media/stems", "media/audio"):
                    (u / sub).mkdir(parents=True, exist_ok=True)
                (u / "data" / "00_video_profile.json").write_text(
                    json.dumps({"duration": 4.0, "localization_mode": "voice_dub"}),
                    encoding="utf-8",
                )
                (u / "data" / "02_bilingual_script.json").write_text(
                    json.dumps([
                        {"id": 0, "start": 0.2, "end": 1.5, "speaker": "F1", "zh_text": f"你好{idx}", "sub_text": f"Xin chào {idx}.", "tts_text": f"Xin chào {idx}."}
                    ], ensure_ascii=False),
                    encoding="utf-8",
                )
                units.append(str(u))

            orig_tts = aa._TTS
            aa._TTS = None
            buf = io.StringIO()
            try:
                with mock.patch.dict(os.environ, {"AICN_CACHE_DIR": str(cache_dir), "AICN_SKIP_VRAM_PROBE": "1"}), \
                     mock.patch.object(aa, "_tts_cuda_available", return_value=True), \
                     mock.patch.object(aa, "_tts_init", side_effect=fake_tts_init), \
                     mock.patch.object(aa, "batch_separate", return_value=None), \
                     mock.patch.object(aa, "cmd_mix", return_value=None), \
                     mock.patch.object(aa, "cmd_master", return_value=None), \
                     mock.patch.object(aa, "cmd_verify", return_value=None), \
                     mock.patch.object(aa.gc, "collect", wraps=gc.collect) as gc_spy, \
                     redirect_stdout(buf):
                    aa.cmd_batch_all(units)
            finally:
                aa._TTS = orig_tts

            out = buf.getvalue()
            self.assertEqual(len(init_calls), 1)
            self.assertEqual(init_calls[0][0], "cuda")
            for u in units:
                self.assertIn(f"{aa.UNIT_READY_MARKER} {os.path.abspath(u)}", out)
            self.assertIsNone(aa._TTS)
            self.assertGreaterEqual(gc_spy.call_count, 4)

    def test_cmd_master_calls_gc_collect(self):
        sr = aa.SR
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "unit_mst"
            for sub in ("data", "media/audio"):
                (ws / sub).mkdir(parents=True, exist_ok=True)
            (ws / "data" / "00_video_profile.json").write_text(
                json.dumps({"duration": 1.0, "localization_mode": "voice_dub"}),
                encoding="utf-8",
            )
            t = np.arange(sr, dtype=np.float32) / sr
            stereo = np.stack([0.1 * np.sin(2 * np.pi * 440 * t)] * 2, axis=1).astype(np.float32)
            sf.write(str(ws / "media" / "audio" / "premaster_48k.wav"), stereo, sr)
            c = dict(aa.DEFAULTS)
            c["master_mode"] = "fast"
            with mock.patch.dict(os.environ, {"AICN_CACHE_DIR": str(Path(td) / "gcache")}), \
                 mock.patch.object(aa.gc, "collect", wraps=gc.collect) as gc_spy:
                aa.cmd_master(str(ws), c)
            self.assertGreaterEqual(gc_spy.call_count, 2)
            self.assertTrue((ws / "media" / "master_audio_48k.wav").is_file())


class TestAicnAudioLoudVocalClamp(unittest.TestCase):
    def test_compute_safe_dub_gain_db_normal_vs_hot_vocals(self):
        cfg = dict(aa.DEFAULTS)
        # Normal vocals (-18 LUFS) -> unclamped, raw_lv_eff = -18.0
        lv_eff, gain, clamped = aa.compute_safe_dub_gain_db(-18.0, -21.0, cfg)
        self.assertFalse(clamped)
        self.assertAlmostEqual(lv_eff, -18.0)

        # Hot vocals (-9.0 LUFS) -> clamped! lv_eff <= -12.5, target <= -11.0
        lv_eff_h, gain_h, clamped_h = aa.compute_safe_dub_gain_db(-9.0, -21.0, cfg)
        self.assertTrue(clamped_h)
        self.assertLessEqual(lv_eff_h, -12.5)
        self.assertLessEqual(gain_h + (-21.0 + 3.0103), -11.0 + 1e-4)

    def test_end_to_end_mix_master_checks_on_hot_vocals(self):
        sr = aa.SR
        dur_s = 6.0
        n = int(sr * dur_s)
        t = np.arange(n, dtype=np.float32) / sr

        # Hot speech-band vocals ~ -9 LUFS, accomp ~ -19 LUFS
        voc_mono = (
            0.22 * np.sin(2 * np.pi * 700 * t)
            + 0.18 * np.sin(2 * np.pi * 1400 * t)
            + 0.12 * np.sin(2 * np.pi * 2400 * t)
        ).astype(np.float32)
        acc_mono = (0.11 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        voc = np.stack([voc_mono, voc_mono], axis=1)
        acc = np.stack([acc_mono, acc_mono], axis=1)

        # Dub active across ~65% of duration (0.0..3.9s), silent for 3.9..6.0s (35% non-dub)
        dub = np.zeros(n, dtype=np.float32)
        active_n = int(3.9 * sr)
        dub[:active_n] = (
            0.09 * np.sin(2 * np.pi * 750 * t[:active_n])
            + 0.07 * np.sin(2 * np.pi * 1500 * t[:active_n])
            + 0.05 * np.sin(2 * np.pi * 2500 * t[:active_n])
        ).astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "unit_hot"
            for sub in ("data", "config", "source", "media/stems", "media/audio"):
                (ws / sub).mkdir(parents=True, exist_ok=True)
            src_mp4 = ws / "source" / "master_source.mp4"
            _make_video(src_mp4, width=320, height=180, dur_s=dur_s, fps=10)
            (ws / "data" / "00_video_profile.json").write_text(
                json.dumps({"slug": "unit_hot", "duration": dur_s, "localization_mode": "voice_dub"}),
                encoding="utf-8",
            )
            sf.write(str(ws / "media" / "stems" / "vocals.wav"), voc, sr)
            sf.write(str(ws / "media" / "stems" / "accomp.wav"), acc, sr)
            sf.write(str(ws / "media" / "audio" / "dub_voice_48k.wav"), dub, sr)

            cfg = dict(aa.DEFAULTS)
            stems_k = ap.stems_key(aa._hash_file(str(src_mp4)), cfg["demucs_model"], aa.STEMS_VERSION)
            (ws / "media" / "stems" / "stems.json").write_text(
                json.dumps({"key": stems_k}), encoding="utf-8"
            )

            with mock.patch.dict(os.environ, {"AICN_CACHE_DIR": str(Path(td) / "gcache")}):
                aa.cmd_mix(str(ws), cfg)
                aa.cmd_master(str(ws), cfg)
                checks, meta = aa._run_audio_checks(str(ws), cfg, return_meta=True)

            by_id = {c["id"]: c for c in checks}
            mix_stats = json.loads((ws / "data" / "03_mix_stats.json").read_text(encoding="utf-8"))
            self.assertTrue(mix_stats["dub_gain_clamped"])
            self.assertLessEqual(mix_stats["orig_vocal_lufs_eff"], -12.5)
            self.assertTrue(by_id["loudness"]["passed"], by_id["loudness"])
            self.assertTrue(by_id["dub_intelligible"]["passed"], by_id["dub_intelligible"])
            self.assertTrue(by_id["original_never_muted"]["passed"], by_id["original_never_muted"])
            self.assertTrue(by_id["original_present"]["passed"], by_id["original_present"])


class TestShortUtteranceDurationBudget(unittest.TestCase):
    def test_tight_1_and_2_syl_overflows_caught_while_reasonable_lines_pass(self):
        # Tight 1-syl (avail=0.38s -> 0.52/0.38=1.37 > 1.22) and 2-syl (avail=0.50s -> 0.68/0.50=1.36 > 1.22)
        tight_segs = [
            {"id": 1, "start": 0.00, "end": 0.35, "speaker": "M1", "tts_text": "Đi."},
            {"id": 2, "start": 0.43, "end": 0.90, "speaker": "F1", "tts_text": "Đi thôi."},
            {"id": 3, "start": 0.98, "end": 2.50, "speaker": "M1", "tts_text": "Chúng ta đi về nhà ngay bây giờ."},
        ]
        errs_tight = vbs.check_tts_duration_budgets(tight_segs, video_dur=5.0)
        self.assertEqual(len(errs_tight), 2, errs_tight)
        self.assertIn("Seg #1", errs_tight[0])
        self.assertIn("Seg #2", errs_tight[1])

        # Reasonable 1-syl (0.50s), 2-syl (0.65s), and multi-syl -> 0 errors
        ok_segs = [
            {"id": 1, "start": 0.00, "end": 0.50, "speaker": "M1", "tts_text": "Đi."},
            {"id": 2, "start": 0.55, "end": 1.20, "speaker": "F1", "tts_text": "Đi thôi."},
            {"id": 3, "start": 1.25, "end": 3.00, "speaker": "M1", "tts_text": "Chúng ta đi về nhà ngay bây giờ."},
        ]
        errs_ok = vbs.check_tts_duration_budgets(ok_segs, video_dur=5.0)
        self.assertEqual(errs_ok, [])


class TestHgToolRetry(unittest.TestCase):
    def test_hg_tool_retry_backoff_invalidate_and_help(self):
        help_res = subprocess.run([NODE_BIN, HG_TOOL, "--help"], capture_output=True, text=True)
        self.assertEqual(help_res.returncode, 0, help_res.stderr)
        self.assertIn("--retries", help_res.stdout)
        self.assertIn("--retry-backoff-ms", help_res.stdout)

        hg_js_literal = json.dumps(HG_TOOL)
        script = f"""
const assert = require('assert');
const hg = require({hg_js_literal});

(async () => {{
  // 1. 2 transient failures -> 3rd attempt succeeds with exponential backoff [10, 20]
  const sleeps = [];
  let attempts = 0;
  const res = await hg.downloadEpisodeWithRetry(
    async (att) => {{
      attempts = att;
      if (att < 3) throw new Error('CDN HTTP 503');
      return 'ok-' + att;
    }},
    {{
      maxAttempts: 3,
      baseBackoffMs: 10,
      sleep: async (ms) => {{ sleeps.push(ms); }},
    }}
  );
  assert.strictEqual(res, 'ok-3');
  assert.strictEqual(attempts, 3);
  assert.deepStrictEqual(sleeps, [10, 20]);

  // 2. Non-transient ENOSPC fails immediately on attempt 1
  let nonTransAttempts = 0;
  await assert.rejects(
    () => hg.downloadEpisodeWithRetry(
      async (att) => {{
        nonTransAttempts = att;
        const e = new Error('ENOSPC: no space left');
        e.code = 'ENOSPC';
        throw e;
      }},
      {{ maxAttempts: 3, baseBackoffMs: 10, sleep: async () => {{}} }}
    ),
    /ENOSPC/
  );
  assert.strictEqual(nonTransAttempts, 1);

  // 3. 3 consecutive transient failures throw after 3 attempts
  let exhaustAttempts = 0;
  await assert.rejects(
    () => hg.downloadEpisodeWithRetry(
      async (att) => {{
        exhaustAttempts = att;
        throw new Error('fetch failed: ECONNRESET');
      }},
      {{ maxAttempts: 3, baseBackoffMs: 5, sleep: async () => {{}} }}
    ),
    /ECONNRESET/
  );
  assert.strictEqual(exhaustAttempts, 3);

  // 4. UpstreamSdkClient.invalidate clears cached entry
  const client = new hg.UpstreamSdkClient('/tmp/fake-repo', {{}});
  client._storeCached('12345678', '1004', {{ model: {{ video_list: [] }}, userAgent: 'UA' }});
  assert.ok(client._readCached('12345678', '1004'));
  client.invalidate('12345678', '1004');
  assert.strictEqual(client._readCached('12345678', '1004'), null);

  console.log('HG_RETRY_OK');
}})().catch(err => {{
  console.error(err);
  process.exit(1);
}});
"""
        node_res = subprocess.run([NODE_BIN, "-e", script], capture_output=True, text=True)
        self.assertEqual(node_res.returncode, 0, node_res.stdout + node_res.stderr)
        self.assertIn("HG_RETRY_OK", node_res.stdout)


if __name__ == "__main__":
    unittest.main()
