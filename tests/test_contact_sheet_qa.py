"""Unit tests for 3x4 Contact Sheet Visual QA across Stage 1 & Stage 5 (v3.3.0)."""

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
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCRIPTS = os.path.join(ROOT, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import aicn_platform as ap  # noqa: E402
import cicd_gate  # noqa: E402
import extract_audit_frames as eaf  # noqa: E402


def _make_synth_av(mp4_path: Path, dur_s: float = 12.0, width: int = 320, height: int = 180) -> None:
    ff = ap.find_tool("ffmpeg")
    subprocess.run([
        ff, "-v", "error", "-y",
        "-f", "lavfi", "-i", f"color=c=navy:s={width}x{height}:d={dur_s}:r=10",
        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={dur_s}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ac", "2", "-ar", "48000",
        str(mp4_path),
    ], check=True)


class TestBuildContactSheet(unittest.TestCase):
    def test_landscape_and_portrait_3x4_contact_sheets(self):
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "frames" / "audit").mkdir(parents=True)

            # 12 landscape 16:9 frames
            land_items = []
            for i in range(12):
                fn = f"frame_{i:02d}.jpg"
                fp = ws / "frames" / "audit" / fn
                Image.new("RGB", (640, 360), (20 * i, 80, 160)).save(fp, "JPEG")
                land_items.append({
                    "timestamp": float(i * 10 + 1),
                    "filename": fn,
                    "rel_path": f"frames/audit/{fn}",
                    "sha256": cicd_gate.sha256_file(str(fp)),
                })

            land_out = ws / "frames" / "audit" / "audit_contact_sheet.jpg"
            meta_l = eaf.build_contact_sheet(land_items, str(ws), str(land_out), cols=4)
            self.assertIsNotNone(meta_l)
            self.assertEqual((meta_l["rows"], meta_l["cols"], meta_l["num_tiles"]), (3, 4, 12))
            self.assertGreater(meta_l["width"], meta_l["height"])
            self.assertEqual(meta_l["sha256"], cicd_gate.sha256_file(str(land_out)))
            with Image.open(land_out) as im:
                self.assertEqual(im.format, "JPEG")
                self.assertEqual(im.size, (meta_l["width"], meta_l["height"]))

            # 12 portrait 9:16 frames -> portrait tile orientation preserved (height > width)
            (ws / "frames" / "qa").mkdir(parents=True)
            port_items = []
            for i in range(12):
                fn = f"p_{i:02d}.jpg"
                fp = ws / "frames" / "qa" / fn
                Image.new("RGB", (360, 640), (160, 20 * i, 90)).save(fp, "JPEG")
                port_items.append({
                    "timestamp": float(i * 5 + 1),
                    "filename": fn,
                    "rel_path": f"frames/qa/{fn}",
                    "sha256": cicd_gate.sha256_file(str(fp)),
                })

            port_out = ws / "frames" / "qa" / "qa_contact_sheet.jpg"
            meta_p = eaf.build_contact_sheet(port_items, str(ws), str(port_out), cols=4)
            self.assertIsNotNone(meta_p)
            self.assertEqual((meta_p["rows"], meta_p["cols"], meta_p["num_tiles"]), (3, 4, 12))
            # Portrait 3x4 sheet is taller than wide: 4*320 < 3*568
            self.assertGreater(meta_p["height"], meta_p["width"])


class TestStage1ContactSheetAndGate(unittest.TestCase):
    def test_extract_audit_frames_and_verify_stage_1_pass_tamper_and_legacy(self):
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "unit_01"
            for sub in ("source", "data", "config", "media/stems", ".cicd", "frames/audit"):
                (ws / sub).mkdir(parents=True, exist_ok=True)
            src = ws / "source" / "master_source.mp4"
            _make_synth_av(src, dur_s=12.0, width=320, height=180)

            # Matching stems + ASR segments covering bursts so verify_stage_1 checks 1..3 pass
            sr = 16000
            t = np.arange(sr * 12) / sr
            voc = (0.05 * np.sin(2 * np.pi * 500 * t)).astype(np.float32)
            sf.write(str(ws / "media" / "stems" / "vocals.wav"), voc, sr)
            sf.write(str(ws / "media" / "stems" / "accomp.wav"), voc * 0.1, sr)

            (ws / "data" / "00_video_profile.json").write_text(
                json.dumps({"slug": "unit_01", "duration": 12.0, "width": 320, "height": 180,
                            "source_video": "source/master_source.mp4", "localization_mode": "voice_dub"}),
                encoding="utf-8",
            )
            distinct_lines = [
                "早上好欢迎收看", "今天天气真不错", "我们一起去公园", "快点把书包拿来",
                "别忘了带雨伞呀", "中午吃什么菜呢", "下午还有数学课", "晚上记得早点睡",
            ]
            (ws / "data" / "01_asr_raw_segments.json").write_text(
                json.dumps([
                    {"id": i + 1, "start": round(i * 1.5, 2), "end": round(i * 1.5 + 1.4, 2), "text": distinct_lines[i]}
                    for i in range(8)
                ], ensure_ascii=False),
                encoding="utf-8",
            )
            cicd_gate.write_gate_token(
                str(ws), 0, "Stage 0", [{"id": "ok", "weight": 100, "passed": True, "detail": "ok"}],
                {}, ["data/00_video_profile.json"]
            )

            # Run extract_audit_frames CLI
            r_ext = subprocess.run(
                [sys.executable, os.path.join(SCRIPTS, "extract_audit_frames.py"),
                 "--video", str(src), "--workspace", str(ws)],
                capture_output=True, text=True,
            )
            self.assertEqual(r_ext.returncode, 0, r_ext.stderr)
            self.assertIn("[CONTACT SHEET]", r_ext.stdout)

            man_p = ws / "data" / "01_extracted_audit_manifest.json"
            man = json.loads(man_p.read_text(encoding="utf-8"))
            self.assertEqual(man["num_frames"], 12)
            self.assertIn("contact_sheet", man)
            cs_path = ws / man["contact_sheet"]["rel_path"]
            self.assertTrue(cs_path.is_file())
            self.assertEqual(cicd_gate.sha256_file(str(cs_path)), man["contact_sheet"]["sha256"])

            # Document all 12 frames in 01_visual_audit_notes.md
            notes_lines = ["# Visual Audit Notes\n"]
            for it in man["frames"]:
                notes_lines.append(f"- {it['filename']} ({it['timestamp']}s): OK")
            (ws / "01_visual_audit_notes.md").write_text("\n".join(notes_lines), encoding="utf-8")

            # 1. PASS with valid contact sheet
            vs1 = os.path.join(SCRIPTS, "verify_stage_1.py")
            with mock.patch.dict(os.environ, {"AICN_CACHE_DIR": str(Path(td) / "gcache")}):
                r_pass = subprocess.run([sys.executable, vs1, "--workspace", str(ws)], capture_output=True, text=True)
            self.assertEqual(r_pass.returncode, 0, r_pass.stdout + r_pass.stderr)
            g1 = json.loads((ws / ".cicd" / "stage_1_gate.json").read_text(encoding="utf-8"))
            self.assertTrue(g1["metrics"]["audit_contact_sheet_verified"])

            # 2. FAIL when audit_contact_sheet.jpg is tampered
            cs_path.write_bytes(b"tampered")
            r_tamper = subprocess.run([sys.executable, vs1, "--workspace", str(ws)], capture_output=True, text=True)
            self.assertNotEqual(r_tamper.returncode, 0)
            self.assertIn("contact_sheet", r_tamper.stdout)

            # 3. FAIL when audit_contact_sheet.jpg is deleted
            cs_path.unlink()
            r_del = subprocess.run([sys.executable, vs1, "--workspace", str(ws)], capture_output=True, text=True)
            self.assertNotEqual(r_del.returncode, 0)
            self.assertIn("contact_sheet", r_del.stdout)

            # 4. PASS on legacy manifest without "contact_sheet"
            man_legacy = {"num_frames": man["num_frames"], "frames": man["frames"]}
            man_p.write_text(json.dumps(man_legacy, indent=2), encoding="utf-8")
            r_leg = subprocess.run([sys.executable, vs1, "--workspace", str(ws)], capture_output=True, text=True)
            self.assertEqual(r_leg.returncode, 0, r_leg.stdout + r_leg.stderr)
            g1_leg = json.loads((ws / ".cicd" / "stage_1_gate.json").read_text(encoding="utf-8"))
            self.assertIsNone(g1_leg["metrics"]["audit_contact_sheet_verified"])


class TestStage5ContactSheetAndGate(unittest.TestCase):
    def test_composite_and_verify_stage_5_pass_tamper_and_legacy(self):
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "unit_01"
            for sub in ("source", "data", "config", "media", ".cicd", "frames/qa"):
                (ws / sub).mkdir(parents=True, exist_ok=True)
            stg = ws / "media" / ".staging_render.mp4"
            _make_synth_av(stg, dur_s=12.0, width=320, height=180)
            (ws / "data" / "00_video_profile.json").write_text(
                json.dumps({"slug": "unit_01", "duration": 12.0, "width": 320, "height": 180}),
                encoding="utf-8",
            )
            for st in range(5):
                cicd_gate.write_gate_token(
                    str(ws), st, f"Stage {st}", [{"id": "ok", "weight": 100, "passed": True, "detail": "ok"}],
                    {}, ["data/00_video_profile.json"]
                )

            comp_py = os.path.join(SCRIPTS, "composite_and_verify.py")
            r_comp = subprocess.run(
                [sys.executable, comp_py, "--workspace", str(ws), "--slug", "unit_01"],
                capture_output=True, text=True,
            )
            self.assertEqual(r_comp.returncode, 0, r_comp.stdout + r_comp.stderr)
            self.assertIn("[CONTACT SHEET]", r_comp.stdout)

            man_p = ws / "data" / "04_qa_frames_manifest.json"
            man = json.loads(man_p.read_text(encoding="utf-8"))
            self.assertEqual(man["num_frames"], 12)
            self.assertIn("contact_sheet", man)
            cs_path = ws / man["contact_sheet"]["rel_path"]
            self.assertTrue(cs_path.is_file())
            self.assertEqual(cicd_gate.sha256_file(str(cs_path)), man["contact_sheet"]["sha256"])

            qa_lines = ["# QA Review Report\n"]
            for it in man["frames"]:
                qa_lines.append(f"| {it['filename']} | PASS |")
            (ws / "04_qa_review_report.md").write_text("\n".join(qa_lines), encoding="utf-8")

            vs5 = os.path.join(SCRIPTS, "verify_stage_5.py")

            # 1. PASS with valid qa_contact_sheet.jpg
            r_pass = subprocess.run([sys.executable, vs5, "--workspace", str(ws)], capture_output=True, text=True)
            self.assertEqual(r_pass.returncode, 0, r_pass.stdout + r_pass.stderr)
            g5 = json.loads((ws / ".cicd" / "stage_5_gate.json").read_text(encoding="utf-8"))
            self.assertTrue(g5["metrics"]["qa_contact_sheet_verified"])
            self.assertTrue((ws / "media" / "final_unit_01_vi.mp4").is_file())

            # 2. FAIL when qa_contact_sheet.jpg is tampered
            cs_path.write_bytes(b"tampered")
            r_tamper = subprocess.run([sys.executable, vs5, "--workspace", str(ws)], capture_output=True, text=True)
            self.assertNotEqual(r_tamper.returncode, 0)
            self.assertIn("contact_sheet", r_tamper.stdout)
            self.assertFalse((ws / "media" / "final_unit_01_vi.mp4").exists())

            # 3. FAIL when qa_contact_sheet.jpg is deleted
            cs_path.unlink()
            r_del = subprocess.run([sys.executable, vs5, "--workspace", str(ws)], capture_output=True, text=True)
            self.assertNotEqual(r_del.returncode, 0)
            self.assertIn("contact_sheet", r_del.stdout)

            # 4. PASS on legacy manifest without "contact_sheet"
            man_legacy = {"num_frames": man["num_frames"], "frames": man["frames"]}
            man_p.write_text(json.dumps(man_legacy, indent=2), encoding="utf-8")
            r_leg = subprocess.run([sys.executable, vs5, "--workspace", str(ws)], capture_output=True, text=True)
            self.assertEqual(r_leg.returncode, 0, r_leg.stdout + r_leg.stderr)
            g5_leg = json.loads((ws / ".cicd" / "stage_5_gate.json").read_text(encoding="utf-8"))
            self.assertIsNone(g5_leg["metrics"]["qa_contact_sheet_verified"])


if __name__ == "__main__":
    unittest.main()
