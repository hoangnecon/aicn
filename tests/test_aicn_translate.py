"""Unit and integration tests for scripts/aicn_translate.py (v3.4.0)."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCRIPTS = os.path.join(ROOT, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import aicn_platform as ap  # noqa: E402
import aicn_translate as at  # noqa: E402
import cicd_gate  # noqa: E402


def _make_wav_for_cues(path: Path, dur_s: float, cues: list[tuple[float, float]], sr: int = 16000) -> None:
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float32) / sr
    wave = np.zeros(n, dtype=np.float32)
    for st, et in cues:
        i0 = max(0, int(round(st * sr)))
        i1 = min(n, int(round(et * sr)))
        if i1 > i0:
            wave[i0:i1] = (
                0.08 * np.sin(2 * np.pi * 650 * t[i0:i1])
                + 0.05 * np.sin(2 * np.pi * 1300 * t[i0:i1])
            ).astype(np.float32)
    sf.write(str(path), wave, sr)


def _make_dummy_mp4(path: Path, dur_s: float, wav_path: Path | None = None) -> None:
    ff = ap.find_tool("ffmpeg")
    if wav_path is not None and wav_path.is_file():
        subprocess.run([
            ff, "-v", "error", "-y",
            "-f", "lavfi", "-i", f"color=c=black:s=160x120:d={dur_s}:r=10",
            "-i", str(wav_path),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path),
        ], check=True)
    else:
        path.write_bytes(b"fake-mp4-placeholder")


def _setup_hub_and_unit(
    base: Path,
    unit_slug: str = "unit_02_ep081_090",
    raw_cues: list[dict] | None = None,
    bible: dict | None = None,
    series_ctx: dict | None = None,
    dur_s: float = 16.0,
) -> tuple[Path, Path]:
    hub = base / "demo-hub"
    (hub / "config").mkdir(parents=True, exist_ok=True)
    (hub / "data").mkdir(parents=True, exist_ok=True)
    (hub / "config" / "series_config.json").write_text(
        json.dumps({"series_slug": "demo-hub", "title_vi": "Demo Series", "voice": "Trúc Ly"}, ensure_ascii=False),
        encoding="utf-8",
    )
    if bible is not None:
        (hub / "config" / "series_bible.json").write_text(json.dumps(bible, ensure_ascii=False, indent=2), encoding="utf-8")
    if series_ctx is not None:
        (hub / "config" / "series_context.json").write_text(json.dumps(series_ctx, ensure_ascii=False, indent=2), encoding="utf-8")

    ws = hub / "units" / unit_slug
    for sub in ("config", "data", "source", "media/stems", ".cicd"):
        (ws / sub).mkdir(parents=True, exist_ok=True)

    (ws / "config" / "project_config.json").write_text(
        json.dumps({"slug": unit_slug, "series_hub_rel": "../..", "localization_mode": "voice_dub"}, ensure_ascii=False),
        encoding="utf-8",
    )
    (ws / "data" / "00_video_profile.json").write_text(
        json.dumps({"slug": unit_slug, "duration": dur_s, "localization_mode": "voice_dub"}),
        encoding="utf-8",
    )
    (ws / "data" / "00_episodes_manifest.json").write_text(
        json.dumps({
            "episodes": [
                {"ep_index": 1, "ep_id": "ep01", "timeline_start_s": 0.0, "timeline_end_s": dur_s * 0.5},
                {"ep_index": 2, "ep_id": "ep02", "timeline_start_s": dur_s * 0.5, "timeline_end_s": dur_s},
            ]
        }),
        encoding="utf-8",
    )

    cues = raw_cues or [
        {"id": 1, "start": 0.5, "end": 2.3, "text": "柔柔快过来", "speaker_cluster": "SPK_01"},
        {"id": 2, "start": 2.5, "end": 4.2, "text": "师父来了吗", "speaker_cluster": "SPK_02"},
        {"id": 3, "start": 4.4, "end": 6.2, "text": "五味石在这里", "speaker_cluster": "SPK_01"},
        {"id": 4, "start": 6.4, "end": 8.4, "text": "太好了A1", "speaker_cluster": "SPK_02"},
        {"id": 5, "start": 9.0, "end": 11.2, "text": "我们出发吧", "speaker_cluster": "SPK_01"},
        {"id": 6, "start": 11.5, "end": 14.0, "text": "一起下山去", "speaker_cluster": "SPK_02"},
    ]
    (ws / "data" / "01_asr_raw_segments.json").write_text(json.dumps(cues, ensure_ascii=False, indent=2), encoding="utf-8")

    spans = [(float(c["start"]), float(c["end"])) for c in cues]
    _make_wav_for_cues(ws / "media" / "stems" / "vocals.wav", dur_s, spans)
    _make_wav_for_cues(ws / "media" / "stems" / "accomp.wav", dur_s, [])
    _make_dummy_mp4(ws / "source" / "master_source.mp4", dur_s, wav_path=ws / "media" / "stems" / "vocals.wav")

    cicd_gate.write_gate_token(str(ws), 0, "Stage 0", [{"id": "ok", "weight": 100, "passed": True, "detail": "ok"}], {}, [])
    cicd_gate.write_gate_token(str(ws), 1, "Stage 1", [{"id": "ok", "weight": 100, "passed": True, "detail": "ok"}], {}, ["data/01_asr_raw_segments.json"])
    return hub, ws


class TestComputeCueBudgetAndBible(unittest.TestCase):
    def test_budget_floors_and_impossible_slot(self):
        # < 0.43s -> impossible_slot=True, max_syl=0
        self.assertEqual(at.compute_cue_budget(0.38, cap_short=1.22, cap_norm=1.26), (0, True))
        self.assertEqual(at.compute_cue_budget(0.42, cap_short=1.22, cap_norm=1.26), (0, True))
        # 0.45s -> 1-syl floor 0.52 / 0.45 = 1.155 <= 1.22 fits, 2-syl 0.68 / 0.45 = 1.51 fails
        self.assertEqual(at.compute_cue_budget(0.45, cap_short=1.22, cap_norm=1.26), (1, False))
        # 0.58s -> 2-syl floor 0.68 / 0.58 = 1.172 <= 1.22 fits
        self.assertEqual(at.compute_cue_budget(0.58, cap_short=1.22, cap_norm=1.26), (2, False))
        # 1.50s -> 8 syls with 0.08s soft pause
        self.assertEqual(at.compute_cue_budget(1.50, cap_short=1.22, cap_norm=1.26), (8, False))

    def test_outline_input_and_prep_bible_variations_chunks_and_cleanup(self):
        bible = {
            "characters": [
                {
                    "speaker_id": "F1",
                    "name_zh": "柔柔",
                    "name_vi": "Nhu Nhu",
                    "spk_clusters": ["SPK_01"],
                    "speech_style": "ngây thơ, lễ phép",
                    "default_self_pronoun": "con",
                },
                {
                    "speaker_id": "M1",
                    "name_zh": "师父",
                    "name_vi": "Sư phụ",
                    "speaker_clusters": ["SPK_02"],
                    "notes": "điềm đạm",
                    "default_self_pronoun": "ta",
                },
                {
                    "speaker_id": "M99",
                    "name_zh": "路人",
                    "name_vi": "Người qua đường",
                    "speaker_clusters": ["SPK_99"],
                    "default_self_pronoun": "tôi",
                },
            ],
            "pronoun_matrix": [
                {"from_speaker": "F1", "to_speaker": "M1", "self_pronoun": "con", "address_pronoun": "sư phụ", "from_ep": 80, "to_ep": 95, "context": "active arc"},
                {"from_speaker": "F1", "to_speaker": "M1", "self_pronoun": "em", "address_pronoun": "anh", "from_ep": 1, "to_ep": 20, "context": "early arc excluded"},
            ],
            "glossary": [
                {"zh": "五味石 / 五味仙石", "vi": "Ngũ Vị Thạch (bảo vật)", "tts_text": "Ngũ Vị Thạch"},
                {"zh": "飘渺仙宗", "vi": "Tiên Tông Phiêu Miểu", "tts_text": "Tiên Tông Phiêu Miểu"},
            ],
        }
        series_ctx = {
            "story_arc": "Nhu Nhu xuống núi",
            "units": {
                "unit_01_ep071_080": {
                    "summary": "Tập trước",
                    "tail_cues": [
                        {"id": i, "ep_id": "ep10", "speaker": "F1", "zh_text": f"旧{i}", "sub_text": f"Cũ {i}."}
                        for i in range(1, 8)
                    ],
                },
                "unit_02_ep081_090": {
                    "summary": "Tập hiện tại",
                    "active_cast": ["F1", "M1"],
                    "tone_notes": "Ấm áp",
                },
            },
        }
        with tempfile.TemporaryDirectory() as td:
            hub, ws = _setup_hub_and_unit(Path(td), "unit_02_ep081_090", bible=bible, series_ctx=series_ctx)
            # Legacy dict glossary check too
            self.assertEqual(len(at._normalize_glossary({"glossary": {"五味石 / 仙石": "Ngũ Vị Thạch"}})), 2)

            out_tsv = at.cmd_outline_input(hub)
            self.assertTrue(out_tsv.is_file())
            out_txt = out_tsv.read_text(encoding="utf-8")
            self.assertIn("unit\tep_id\ttime_s\tspk_cluster\tzh_text", out_txt)
            self.assertIn("unit_02_ep081_090\tep01\t0.50\tSPK_01\t柔柔快过来", out_txt)

            # Seed stale chunk_99.tsv (must be deleted) and chunk_01_draft.tsv (must be preserved!)
            chunks_dir = ws / "data" / "chunks"
            chunks_dir.mkdir(parents=True, exist_ok=True)
            (chunks_dir / "chunk_99.tsv").write_text("stale", encoding="utf-8")
            (chunks_dir / "chunk_01_draft.tsv").write_text("keep-me", encoding="utf-8")

            pkt = at.cmd_prep(ws, chunk_size=3, overlap=2)
            self.assertEqual(len(pkt["cues"]), 6)
            self.assertEqual(len(pkt["chunks"]), 2)
            self.assertFalse((chunks_dir / "chunk_99.tsv").exists())
            self.assertTrue((chunks_dir / "chunk_01_draft.tsv").is_file())

            # Chunk 2 must have CONTEXT_OVERLAP header
            c2_txt = (chunks_dir / "chunk_02.tsv").read_text(encoding="utf-8")
            self.assertIn("# CONTEXT_OVERLAP (READ-ONLY", c2_txt)
            self.assertIn("id=2", c2_txt)
            self.assertIn("id=3", c2_txt)

            # Context MD filters out M99, excludes ep 1..20 rule, includes last 5 tail_cues & glossary hit
            ctx_md = (ws / "data" / "02_translator_context.md").read_text(encoding="utf-8")
            self.assertIn("`F1`", ctx_md)
            self.assertIn("`M1`", ctx_md)
            self.assertNotIn("`M99`", ctx_md)
            self.assertIn("active arc", ctx_md)
            self.assertNotIn("early arc excluded", ctx_md)
            self.assertIn("Ngũ Vị Thạch", ctx_md)
            self.assertNotIn("Tiên Tông Phiêu Miểu", ctx_md)
            self.assertIn("Cũ 7.", ctx_md)
            self.assertNotIn("Cũ 1.", ctx_md)

            # Worksheet glossary_hits MUST use clean tts_text without parenthetical notes
            c1_txt = (chunks_dir / "chunk_01.tsv").read_text(encoding="utf-8")
            self.assertIn("五味石=Ngũ Vị Thạch\t五味石在这里", c1_txt)
            self.assertNotIn("(bảo vật)", c1_txt)


class TestApplyHygieneDropMergeAndPatchRoundtrip(unittest.TestCase):
    def test_auto_hygiene_chunk_merge_drop_and_merge_guards(self):
        raw_cues = [
            {"id": 1, "start": 0.5, "end": 0.85, "text": "嗯", "speaker_cluster": "SPK_01"},   # nxt=1.25 -> avail=0.70 (NOT impossible)
            {"id": 2, "start": 1.25, "end": 1.45, "text": "啊", "speaker_cluster": "SPK_01"},  # nxt=1.60 -> avail=0.30 (impossible!)
            {"id": 3, "start": 1.60, "end": 2.40, "text": "我有", "speaker_cluster": "SPK_01"},
            {"id": 4, "start": 2.50, "end": 3.40, "text": "话要说A1", "speaker_cluster": "SPK_01"},
        ]
        bible = {
            "characters": [
                {"speaker_id": "F1", "name_zh": "柔柔", "name_vi": "Nhu Nhu", "speaker_clusters": ["SPK_01"], "voice_id": "Hải Đăng"},
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            hub, ws = _setup_hub_and_unit(Path(td), "unit_01", raw_cues=raw_cues, bible=bible, dur_s=5.0)
            at.cmd_prep(ws, chunk_size=2, overlap=1)

            # Chunk 1 draft with BOM, CRLF, markdown fences, speaker alias "Nhu Nhu", legal [DROP] on id=2
            c1_draft = "\ufeff```tsv\r\nid\tspeaker\tsub_text\ttts_text\r\n1\tNhu Nhu\tVâng...,, thưa\tVâng...,, thưa.\r\n2\tF1\t[DROP]\t[DROP]\r\n```\r\n"
            (ws / "data" / "chunks" / "chunk_01_draft.tsv").write_text(c1_draft, encoding="utf-8")
            # Chunk 2 draft with 3-column row + [MERGE_PREV] + mixed alphanum A1
            c2_draft = "# comment\n3\tSPK_01\tCon có chuyện\n4\tF1\t[MERGE_PREV] muốn nói A1.\t[MERGE_PREV] muốn nói A1.\n"
            (ws / "data" / "chunks" / "chunk_02_draft.tsv").write_text(c2_draft, encoding="utf-8")

            rc = at.cmd_apply(ws, no_validate=True)
            self.assertEqual(rc, 0)
            segs = json.loads((ws / "data" / "02_bilingual_script.json").read_text(encoding="utf-8"))
            self.assertEqual(len(segs), 2)
            # Hygiene checks
            self.assertEqual(segs[0]["speaker"], "F1")
            self.assertEqual(segs[0]["voice"], "Trúc Ly")  # 100% Trúc Ly enforced!
            self.assertEqual(segs[0]["sub_text"], "Vâng…, thưa")
            self.assertEqual(segs[0]["tts_text"], "Vâng…, thưa.")
            # Merge checks
            self.assertEqual(segs[1]["raw_ids"], [3, 4])
            self.assertAlmostEqual(segs[1]["start"], 1.60)
            self.assertAlmostEqual(segs[1]["end"], 3.40)
            self.assertEqual(segs[1]["sub_text"], "Con có chuyện muốn nói A1.")
            self.assertEqual(segs[1]["tts_text"], "Con có chuyện muốn nói <en>A1</en>.")

            # Illegal [DROP] on cue 1 (not impossible_slot) MUST fail with code 2
            bad_draft = ws / "data" / "bad_draft.tsv"
            bad_draft.write_text("1\tF1\t[DROP]\t[DROP]\n2\tF1\t[DROP]\t[DROP]\n3\tF1\tCon nói.\tCon nói.\n4\tF1\tĐi thôi.\tĐi thôi.\n", encoding="utf-8")
            self.assertEqual(at.cmd_apply(ws, draft_path=bad_draft, no_validate=True), 2)
            fixlist = json.loads((ws / "data" / "02_translation_fixlist.json").read_text(encoding="utf-8"))
            self.assertTrue(any("illegal_drop" in r for it in fixlist["items"] for r in it["reasons"]))

            # Illegal [MERGE_PREV] across gap > 1.2s MUST fail with code 2
            raw_cues_gap = [
                {"id": 1, "start": 0.5, "end": 1.2, "text": "A", "speaker_cluster": "SPK_01"},
                {"id": 2, "start": 3.0, "end": 3.8, "text": "B", "speaker_cluster": "SPK_01"},
            ]
            hub2, ws2 = _setup_hub_and_unit(Path(td), "unit_02", raw_cues=raw_cues_gap, bible=bible, dur_s=5.0)
            gap_draft = ws2 / "data" / "gap_draft.tsv"
            gap_draft.write_text("1\tF1\tCâu một.\tCâu một.\n2\tF1\t[MERGE_PREV]\t[MERGE_PREV]\n", encoding="utf-8")
            self.assertEqual(at.cmd_apply(ws2, draft_path=gap_draft, no_validate=True), 2)
            fixlist2 = json.loads((ws2 / "data" / "02_translation_fixlist.json").read_text(encoding="utf-8"))
            self.assertTrue(any("illegal_merge" in r for it in fixlist2["items"] for r in it["reasons"]))

    def test_real_validate_fail_fixlist_patch_pass_100_and_series_context_update(self):
        bible = {
            "characters": [
                {"speaker_id": "F1", "name_zh": "柔柔", "name_vi": "Nhu Nhu", "speaker_clusters": ["SPK_01"]},
                {"speaker_id": "M1", "name_zh": "师父", "name_vi": "Sư phụ", "speaker_clusters": ["SPK_02"]},
            ],
        }
        series_ctx = {
            "story_arc": "Hành trình xuống núi",
            "units": {
                "unit_01_ep01_02": {"summary": "Sư phụ tiễn Nhu Nhu", "active_cast": ["F1", "M1"]},
            },
        }
        with tempfile.TemporaryDirectory() as td:
            hub, ws = _setup_hub_and_unit(Path(td), "unit_01_ep01_02", bible=bible, series_ctx=series_ctx, dur_s=16.0)
            at.cmd_prep(ws, chunk_size=55)

            # Cue 2 has avail_s=1.85s (max_syl=10); give it a 16-syl overflow line -> must FAIL and emit fixlist ONLY for id=2!
            draft_p = ws / "data" / "02_translation_draft.tsv"
            draft_p.write_text(
                "\n".join([
                    "id\tspeaker\tsub_text\ttts_text",
                    "1\tF1\tNhu Nhu mau lại đây.\tNhu Nhu mau lại đây.",
                    "2\tM1\tHôm nay sư phụ đã chuẩn bị rất nhiều đồ ăn ngon cho con mang xuống núi rồi đây.\tHôm nay sư phụ đã chuẩn bị rất nhiều đồ ăn ngon cho con mang xuống núi rồi đây.",
                    "3\tF1\tNgũ Vị Thạch ở đây.\tNgũ Vị Thạch ở đây.",
                    "4\tM1\tTốt lắm A1.\tTốt lắm A1.",
                    "5\tF1\tChúng ta xuất phát thôi.\tChúng ta xuất phát thôi.",
                    "6\tM1\tCùng nhau xuống núi nào.\tCùng nhau xuống núi nào.",
                ]) + "\n",
                encoding="utf-8",
            )
            rc_fail = at.cmd_apply(ws, draft_path=draft_p, no_validate=False)
            self.assertEqual(rc_fail, 2)
            fixlist = json.loads((ws / "data" / "02_translation_fixlist.json").read_text(encoding="utf-8"))
            self.assertEqual([it["id"] for it in fixlist["items"]], [2])
            self.assertGreater(fixlist["items"][0]["current_syl"], fixlist["items"][0]["target_max_syl"])

            # Surgically patch ONLY id=2 via CLI -> must PASS 100/100, delete fixlist, and update series_context tail_cues!
            fixes_tsv = ws / "data" / "fixes.tsv"
            fixes_tsv.write_text("2\tM1\tSư phụ tới rồi đây.\tSư phụ tới rồi đây.\n", encoding="utf-8")
            rc_pass = subprocess.run(
                [sys.executable, os.path.join(SCRIPTS, "aicn_translate.py"), "patch", "--unit", str(ws), "--fixes", str(fixes_tsv)],
                capture_output=True, text=True,
            )
            self.assertEqual(rc_pass.returncode, 0, rc_pass.stdout + rc_pass.stderr)
            self.assertFalse((ws / "data" / "02_translation_fixlist.json").exists())

            gate = json.loads((ws / ".cicd" / "stage_2_gate.json").read_text(encoding="utf-8"))
            self.assertEqual(gate["status"], "PASS")
            self.assertEqual(gate["score"], 100.0)

            ctx_after = json.loads((hub / "config" / "series_context.json").read_text(encoding="utf-8"))
            self.assertEqual(ctx_after["story_arc"], "Hành trình xuống núi")
            self.assertEqual(ctx_after["units"]["unit_01_ep01_02"]["summary"], "Sư phụ tiễn Nhu Nhu")
            tail = ctx_after["units"]["unit_01_ep01_02"]["tail_cues"]
            self.assertEqual(len(tail), 5)
            self.assertEqual([t["id"] for t in tail], [2, 3, 4, 5, 6])
            self.assertEqual(tail[0]["sub_text"], "Sư phụ tới rồi đây.")

    def test_patch_then_apply_preserves_patch_malformed_chunk_and_custom_audio_mix(self):
        bible = {
            "characters": [
                {"speaker_id": "F1", "name_zh": "柔柔", "name_vi": "Nhu Nhu", "speaker_clusters": ["SPK_01"]},
                {"speaker_id": "M1", "name_zh": "师父", "name_vi": "Sư phụ", "speaker_clusters": ["SPK_02"]},
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            hub, ws = _setup_hub_and_unit(Path(td), "unit_01_ep01_02", bible=bible, dur_s=16.0)
            # Custom tight audio_mix.json (max_tempo=1.10 -> cap_norm=1.08)
            (ws / "config" / "audio_mix.json").write_text(json.dumps({"max_tempo": 1.10}), encoding="utf-8")
            pkt = at.cmd_prep(ws, chunk_size=3)
            self.assertEqual(pkt["pacing_cfg"]["max_tempo"], 1.10)
            self.assertAlmostEqual(pkt["pacing_cfg"]["cap_norm"], 1.08, places=3)

            # 1) Malformed chunk draft line must surface in fixlist (not silently swallowed!)
            (ws / "data" / "chunks" / "chunk_01_draft.tsv").write_text(
                "1\tF1\tNhu Nhu mau lại đây.\tNhu Nhu mau lại đây.\n"
                "BAD_ROW_NO_TABS\n"
                "2\tM1\tSư phụ tới rồi.\tSư phụ tới rồi.\n"
                "3\tF1\tNgũ Vị Thạch ở đây.\tNgũ Vị Thạch ở đây.\n",
                encoding="utf-8",
            )
            (ws / "data" / "chunks" / "chunk_02_draft.tsv").write_text(
                "4\tM1\tTốt lắm A1.\tTốt lắm A1.\n"
                "5\tF1\tChúng ta xuất phát.\tChúng ta xuất phát.\n"
                "6\tM1\tCùng xuống núi nào.\tCùng xuống núi nào.\n",
                encoding="utf-8",
            )
            self.assertEqual(at.cmd_apply(ws, no_validate=True), 2)
            bad_fl = json.loads((ws / "data" / "02_translation_fixlist.json").read_text(encoding="utf-8"))
            self.assertTrue(any("malformed_tsv_columns" in r for it in bad_fl["items"] for r in it["reasons"]))

            # 2) Fix chunk_01 with cue 2 line that passes 1.26x (10 syl -> 2.07s / 1.85s = 1.12x) but FAILS custom 1.08x!
            (ws / "data" / "chunks" / "chunk_01_draft.tsv").write_text(
                "1\tF1\tNhu Nhu mau lại đây.\tNhu Nhu mau lại đây.\n"
                "2\tM1\tHôm nay sư phụ vừa xuống núi thăm con đây.\tHôm nay sư phụ vừa xuống núi thăm con đây.\n"
                "3\tF1\tNgũ Vị Thạch ở đây.\tNgũ Vị Thạch ở đây.\n",
                encoding="utf-8",
            )
            self.assertEqual(at.cmd_apply(ws, from_chunks=True, no_validate=False), 2)
            fl = json.loads((ws / "data" / "02_translation_fixlist.json").read_text(encoding="utf-8"))
            self.assertEqual([it["id"] for it in fl["items"]], [2])
            self.assertTrue(any("1.08x" in r for r in fl["items"][0]["reasons"]))
            self.assertTrue(any(c["id"] == "syllable_and_tts_duration_budget" for c in fl["failed_checks"]))

            # 3) Patch id=2, then run apply AGAIN without --draft -> patched 02_translation_draft.tsv MUST NOT be overwritten by older chunks!
            fixes_tsv = ws / "data" / "fixes.tsv"
            fixes_tsv.write_text("2\tM1\tSư phụ tới rồi.\tSư phụ tới rồi.\n", encoding="utf-8")
            self.assertEqual(at.cmd_patch(ws, fixes_tsv, no_validate=False), 0)
            self.assertEqual(at.cmd_apply(ws, no_validate=False), 0)
            segs = json.loads((ws / "data" / "02_bilingual_script.json").read_text(encoding="utf-8"))
            self.assertEqual(segs[1]["sub_text"], "Sư phụ tới rồi.")


if __name__ == "__main__":
    unittest.main()
