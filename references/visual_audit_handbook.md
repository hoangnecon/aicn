# Visual Keyframe Audit & ASR Disambiguation Handbook (`v3.4.0`)

In `v3.4.0`, Stage 1 (`run_asr_and_scan.py --mode auto`) automatically extracts on-screen Chinese dialogue via **Hardsub OCR v1.1 (`ocr_hardsub.py`, `ocr-1.1`)** whenever centered bottom hardsubs are present (bottom-45% ROI calibration, static disclaimer/watermark auto-exclusion with `>= 6px` clearance, hub-level `subtitle_roi.json` `0.0s` cross-unit reuse, `--roi y0,h` override, and defensive `strip_static_disclaimer_text()` filtering), tags utterances with cross-unit **CAM++ `speaker_cluster` IDs (`speaker_diar.py`, `diar-1.0`)**, and renders three high-leverage visual inspection sheets:
- `frames/audit/roi_calibration.jpg`: **2×2 ROI calibration proof** showing `y_scan0`, **GREEN** locked dialogue ROI, and **RED** excluded static disclaimers/watermarks (always inspect alongside `audit_contact_sheet.jpg`; pass `--roi y0,h` if a custom crop is ever needed).
- `frames/audit/audit_contact_sheet.jpg`: orientation-aware **`3x4` labeled contact sheet** covering all 12 audit keyframes in **1 `read_file` call** (`12×` fewer image reads; SHA-256 verified by `verify_stage_1.py` while remaining 100% backward compatible with individual `frames/audit/frame_XXXXs.jpg` zoom-ins).
- `frames/audit/speaker_portraits.jpg`: 2–3 cleanest well-spaced frames per `SPK_xx` cluster so agents can map `SPK_01`, `SPK_02`, ... cleanly to character names and pronouns in `config/series_bible.json` (and `config/series_speaker_bank.json`).

---

## 1. Visual Layers to Inspect in `roi_calibration.jpg`, `audit_contact_sheet.jpg` & `speaker_portraits.jpg`

Inspect `frames/audit/audit_contact_sheet.jpg` and `frames/audit/speaker_portraits.jpg` via `read_file` first (opening individual `frames/audit/frame_XXXXs.jpg` only when zooming in on dense text or anomalies):

| Visual Layer | What to Look For | Impact on Localization |
| :--- | :--- | :--- |
| **1. On-Screen Dialogue / Hardsubs (if present)** | Exact Chinese characters (`汉字`) or English tokens burned into the source frame. | Overrides phonetic Whisper homophones (`Ancelope` -> `Anthropic`, `DPSK21` -> `DeepSeek-R1`, character surname homophones). |
| **2. Center Action / Slides / UI Pointers** | Highlighted text, diagrams, props, phone screens, contracts, system HUDs (e.g., `<\|user\|>`, `<\|end\|>`, `Fire-Flyer 3FS`, drama system pop-ups). | Locks **Visual Anchor Timing**: ensures the Vietnamese dub names the exact on-screen entity at the right moment and matches Pass 2B recovered lines to visible speakers. |
| **3. Floating Impact Text (`花字` / Callouts)** | Large stylized pop-up banners or drama titles (`批量创建账号`, `系统任务`, `监督微调`). | Confirms scene context, proper names, and comedic/dramatic register. |
| **4. Lower-Thirds & Character Nameplates** | Chyrons introducing characters, titles, CEOs, or locations (`黄仁勋`, `Dario Amodei`, character roles). | Locks spelling and gender/hierarchy in `config/series_bible.json` before Stage 2 translation. |

---

## 2. Systematic Chinese ASR Homophone Trap Catalog

### A. AI, Software & Hardware Traps
| Whisper Phonetic Error | True On-Screen Text | Correct Vietnamese Adaptation |
| :--- | :--- | :--- |
| `Ancelope` / `安瑟罗` / `安索匹克` | `Anthropic` | `Anthropic` (`<en>An thro pic</en>`) |
| `克劳德` / `Cloud` | `Claude` | `Claude` (`<en>Claude</en>`) |
| `DPSK21` / `Deep Sick` | `DeepSeek-R1` | `DeepSeek-R1` (`<en>Deep Seek R one</en>`) |
| `DSH 3FS Deep in Four` | `DSH, 3FS, DeepInfer` | `DSH, 3FS, DeepInfer` (`<en>D S H</en>, <en>Three F S</en>, <en>Deep In fer</en>`) |
| `千问` / `前文` / `Queen` | `通义千问` / `Qwen` | `Qwen` (`<en>Quen</en>`) |
| `思维链` -> mistranslated as `4 năm` | `思维链 (Chain of Thought)` | `chuỗi suy luận` |
| `微调` -> mistranslated as `mùi vị` | `监督微调 (SFT)` | `tinh chỉnh có giám sát (SFT)` |
| `爬虫` -> mistranslated as `bò sát` | `网络爬虫 (Crawler)` | `công cụ thu thập dữ liệu (crawler)` |
| `中转站` -> `trạm xe buýt` | `API 中转站` | `trạm trung chuyển API` |
| `算力` -> `toán lực` | `算力 (Compute)` | `năng lực tính toán` / `hạ tầng GPU` |
| `幻觉` -> `ảo giác ma thuật` | `模型幻觉 (Hallucination)` | `ảo giác (hallucination)` |
| `对齐` -> `xếp hàng ngang` | `安全对齐 (Alignment)` | `căn chỉnh an toàn (alignment)` |
| `套壳` -> `bọc vỏ ốc` | `套壳模型 (Wrapper)` | `bọc vỏ API (wrapper)` |

### B. Drama, Business, Finance & Internet Culture Traps
| Whisper / Literal Error | True On-Screen Text | Correct Vietnamese Adaptation |
| :--- | :--- | :--- |
| `割韭菜` -> `cắt hẹ` | `割韭菜` | `lùa gà` / `vặt lông người dùng` |
| `护城河` -> `hào nước quanh thành` | `技术护城河 (Moat)` | `lợi thế độc quyền` / `hào phòng thủ công nghệ` |
| `内卷` -> `cuộn vào trong` | `内卷` | `cạnh tranh khốc liệt` / `đua nhau đốt sức` |
| `草台班子` -> `gánh hát cỏ` | `草台班子` | `đội ngũ chắp vá` / `tổ chức nghiệp dư` |
| `白嫖` -> `chơi chùa` | `白嫖算力 / 数据` | `xài chùa` / `khai thác miễn phí` |
| `闭源` vs `开源` | `闭源` / `开源` | `mã nguồn đóng` / `mã nguồn mở` |

---

## 3. How to Populate `01_visual_audit_notes.md` (Mandatory Gate Format)

`verify_stage_1.py` parses `01_visual_audit_notes.md` and verifies that **every single frame** listed in `data/01_extracted_audit_manifest.json` (`>= 10` frames, prioritizing Pass 2B recovered timestamps + stratified checkpoints) has a documented row. Use this exact Markdown table format:

```markdown
| Timestamp (s) | Frame File | Raw Whisper ASR Text | Visual On-Screen Context / Text | Corrected Term & Notes |
| :--- | :--- | :--- | :--- | :--- |
| `18.0s` | `frame_0018s.jpg` | `Ancelope 中转站` | Slide: `批量创建账号 / 第三方中转 / Anthropic` | Fix `Ancelope` -> `Anthropic`; translate `第三方中转` as `trạm trung chuyển bên thứ ba` |
| `113.0s` | `frame_0113s.jpg` | `user标签 end标签` | Red pencil pointing at `<\|end\|>` after `<\|user\|>` and `<\|assistant\|>` | Keep 3 separate short clauses locked to `108.1s`, `110.0s`, `111.8s` so each tag matches the pointer |
```
