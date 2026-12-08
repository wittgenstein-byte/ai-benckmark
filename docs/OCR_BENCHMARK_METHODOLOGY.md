# ระเบียบวิธีและการตั้งค่าการวัดผล Thai Government OCR Benchmark (10 Models)

เอกสารนี้สรุปรายละเอียดเชิงเทคนิคของระบบวัดผล OCR เอกสารราชการไทย (**10 โมเดลใน config หลัก**) ตั้งแต่การคัดเลือกชุดข้อมูล การตั้งค่าเฉพาะของแต่ละโมเดล ขั้นตอน Pre-processing / Post-processing ไปจนถึงสูตรคำนวณตัวชี้วัดแบบ 2 แกน (Two-Track Evaluation) และข้อสังเกตด้านความยุติธรรมในการเปรียบเทียบ

---

## 1. ภาพรวมระบบและสภาพแวดล้อมการทดสอบ

- **รูปแบบการทำงาน (Ephemeral Pull → Serve → Purge)**: เพื่อไม่ให้โมเดลขนาดใหญ่แย่งหน่วยความจำกัน ระบบจะดาวน์โหลด weights ทีละโมเดลเข้า `ephemeral_cache/`, รันทดสอบพร้อมบันทึก checkpoint ทุก **20 หน้า**, สร้างภาพ Diff / Bounding-Box Overlay แล้วหยุด container พร้อมลบ weights คืนพื้นที่ดิสก์ก่อนเริ่มโมเดลถัดไป (`purge_weights_after_model: true`)
- **เครื่องทดสอบ**: config หลักออกแบบสำหรับ NVIDIA DGX Spark ส่วนการเทียบกับ RTX A2000 12 GB ใช้ config กลางในหัวข้อ 7
- **Runtime Container หลัก**:
  - `ocr-vllm-spark:latest` สำหรับ VLM / OpenThai OCR MD ใช้ vLLM base ที่เข้ากับ GPU และบันทึกเวอร์ชัน runtime ที่รันจริงตามหัวข้อ 7.1
  - `ocr-pipelines-spark:latest`: Python venv (`system-site-packages`) สำหรับ Tesseract 5, AksonOCR-Lite, Docling + EasyOCR และ PaddleOCR PP-OCRv5 Thai
- **การอุ่นเครื่องและ Timeout**: `warmup_pages: 2` หน้า (ไม่รวมในสถิติ), `request_timeout_s: 300.0` วินาที/หน้า (หากเกินเวลาหรือเกิด error จะบันทึกเป็น `success = False` แต่หากตอบกลับมาก่อน timeout แม้ข้อความจะว่างหรือ JSON ถูกตัดท้ายจาก `max_tokens` จะยังถือเป็น `success = True`)

---

## 2. ชุดข้อมูลทดสอบและวิธีสุ่มตัวอย่าง (Test Dataset & Sampling)

อ้างอิงจาก [dataset.py](file:///c:/Users/narawit.s/dev/benchmark/ocr_benchmark/dataset.py) และ [ocr_models.yaml](file:///c:/Users/narawit.s/dev/benchmark/configs/ocr_models.yaml):

- **ชุดข้อมูล**: `narawit16/thai-govern-test-ocr` (Hugging Face)
- **การคัดกรอง Ground Truth**: ใช้เฉพาะหน้าที่ผ่านการตรวจทานโดยมนุษย์ (`only_human_verified: true`, `gt_status = "human_verified"`) ตรวจจำนวนหน้าที่คัดได้จาก manifest ของรอบนั้น สำหรับผลเทียบข้ามเครื่องให้ยืนยันสถานะของทั้ง 100 หน้าตามหัวข้อ 7.2
- **การสุ่มตัวอย่าง (Proportional Stratified Sampling)**:
  - สุ่มคัดเลือก **100 หน้า** ด้วย `sample_seed: 42` โดยแบ่งโควตาตามสัดส่วนจำนวนหน้าของแต่ละ config (largest-remainder allocation) เพื่อให้ตัวแทนเอกสารราชการทุกหมวดหมู่ครบถ้วน
  - ทุกโมเดลรันบน **100 หน้าเดียวกันทั้งหมด** (เก็บ manifest และไฟล์ภาพ PNG ไว้ใน `ocr_benchmark_data/dataset_100/`)
  - รองรับการแก้ไข Ground Truth เพิ่มเติมผ่าน `gt_overrides.json` และการคำนวณคะแนนใหม่แบบ offline (`--re-evaluate`)

---

## 3. รายชื่อโมเดล ความเชี่ยวชาญเฉพาะทาง และ Configuration

อ้างอิงจาก [ocr_models.yaml](file:///c:/Users/narawit.s/dev/benchmark/configs/ocr_models.yaml) และ [ocr_models.json](file:///c:/Users/narawit.s/dev/benchmark/configs/ocr_models.json):

| ลำดับ | ชื่อโมเดล (`name`) | ความเชี่ยวชาญเฉพาะทาง / สถาปัตยกรรม | Runtime / Precision | `concurrency` | Context / Max Tokens | พารามิเตอร์สำคัญ |
|---:|---|---|---|---|---|---|
| 1 | `tesseract5-tha` | **Classic CPU OCR** — เน้นข้อความพิมพ์มาตรฐาน ภาษาไทย+อังกฤษ (`tessdata_best`) | CLI (`tesseract`) CPU | `8` | - | `--oem 1 --psm 3 -l tha+eng` |
| 2 | `akson-ocr-lite` | **Lightweight Thai ONNX OCR** — โมเดลขนาดเล็กเฉพาะภาษาไทย รันบน ONNXRuntime | Python/CLI (`aksonocr`) ONNX | `4` | - | `Remtir/AksonOCR-Lite` |
| 3 | `openthai-ocr-md-2.0` | **Document Parser VLM (0.63B)** — Fine-tune จาก Nemotron Parse สำหรับเอกสารไทย-อังกฤษ แปลงเป็น Markdown + HTML Table + BBox | `vLLM` (BF16) | `8` | `16384` / `8192` | `rev: v2.0.0`, `gpu_util: 0.25`, `max_num_seqs: 16`, `rep_penalty: 1.1`, `top_k: 1` |
| 4 | `openthai-ocr-md-2.1` | **Document Parser VLM (0.63B v2.1)** — รุ่นอัปเกรดของ OpenThai OCR Markdown รองรับตารางซับซ้อนและภาพถ่ายเอกสาร | `vLLM` (BF16) | `8` | `16384` / `8192` | `rev: v2.1.0`, `gpu_util: 0.25`, `max_num_seqs: 16` |
| 5 | `openthai-ocr-md-2.2` | OpenThai OCR Markdown 2.2 (0.63B) | `vLLM` (BF16) | `8` | `16384` / `8192` | `rev: v2.2.2`, `gpu_util: 0.25`, `max_num_seqs: 16` |
| 6 | `typhoon-ocr-2` | **Thai Layout & Document VLM (2B)** — เชี่ยวชาญการแยก Layout 13 ประเภท (header, title, table, formula, footer ฯลฯ) พร้อมพิกัด BBox | `vLLM` (BF16) | `4` | `40960` / `16384` | `gpu_util: 0.45`, `--mm-processor-kwargs '{"min_pixels": 2048, "max_pixels": 16777216}'`, `rep_penalty: 1.05`, `--enforce-eager`, `enable_thinking: false` |
| 7 | `qwen36-35b-a3b-vlm` | **General Frontier MoE VLM (35B-A3B)** — โมเดลวิชันอเนกประสงค์ขนาดใหญ่ ความเข้าใจบริบทและตารางสูง | `vLLM` (BF16) | `4` | `16384` / `8192` | `gpu_util: 0.85` (auto-clamp ตาม RAM), `max_num_seqs: 16`, `timeout: 600s`, `min_free_mem: 76 GB` |
| 8 | `docling-easyocr` | **Layout Pipeline + EasyOCR (`th+en`)** — ใช้ Docling `DocumentConverter` จัดโครงสร้างเอกสารและส่งออกเป็น Markdown | Python (`docling` + `easyocr`) | `1` | - | `use_gpu: true` (เปิด GPU อัตโนมัติเมื่อ `torch.cuda.is_available()`), serialize ด้วย `RLock` + แยก `TORCHINDUCTOR_CACHE_DIR` |
| 9 | `paddleocr-ppocrv5-thai` | **PP-StructureV3 + PP-TableMagic (`PP-OCRv5 Thai`)** — แยก Layout + General Table Recognition v2 (`HTML Table`) คู่กับ `PP-OCRv5_server_det` + `th_PP-OCRv5_mobile_rec` | PaddleOCR 3.x (ONNX/Paddle) | `1` | - | `pipeline: pp_structurev3`, `use_table_recognition: true`, `cpu_threads: 8`, ปิด orientation/unwarping |
| 10 | `openthai2.0-qwen3.8-27b` | **Thai-Adapted Large VLM (27B)** — โมเดลวิชันขนาดใหญ่ที่ปรับจูนภาษาไทยและเอกสารเฉพาะทาง | `vLLM` (BF16) | `1` | `16384` / `8192` | `gpu_util: 0.65`, `max_num_seqs: 1`, `max_batched_tokens: 2048`, `rep_penalty: 1.05`, `timeout: 600s`, `--enforce-eager`, `min_free_mem: 60 GB` |

> **หมายเหตุ**: ทุกโมเดลที่ใช้ VLM/LLM ตั้งค่า `temperature: 0.0` (Deterministic greedy decoding) และ `--limit-mm-per-prompt '{"image": 1}'`

---

## 4. ขั้นตอน Pre-processing และ Prompt Engineering

อ้างอิงจาก [engines.py](file:///c:/Users/narawit.s/dev/benchmark/ocr_benchmark/engines.py):

1. **กลุ่ม Traditional / Pipeline OCR**:
   - **Tesseract 5**: ส่งไฟล์ภาพ PNG เข้า `tesseract <image> stdout -l tha+eng --oem 1 --psm 3 tsv` โดยตรง
   - **AksonOCR-Lite**: ส่ง path ภาพเข้า `aksonocr.ocr(image_path)` (หรือ CLI fallback)
   - **Docling + EasyOCR**: ส่งภาพเข้า `DocumentConverter` ของ Docling โดยกำหนด `PdfPipelineOptions` / `ImageFormatOption` ให้เปิด `do_ocr = True` ด้วย `EasyOcrOptions(lang=["th", "en"])`
   - **PaddleOCR PP-StructureV3 + PP-TableMagic (PP-OCRv5 Thai)**: รันผ่าน `PPStructureV3` (รองรับโหมด `table_v2` / `TableRecognitionPipelineV2` ด้วย) โดยเปิด `use_table_recognition=True` เพื่อสกัดตารางเป็น HTML คู่กับ `PP-OCRv5_server_det` และ `th_PP-OCRv5_mobile_rec` (เลือกใช้ Paddle native หากติดตั้งไว้ หรือ ONNXRuntime `CPUExecutionProvider` 4 threads อัตโนมัติ), ปิดโมดูลหมุน/ดัดภาพ/สูตร/ตราประทับ (`False`)
2. **กลุ่ม OpenThai OCR Markdown 2.0 / 2.1 / 2.2 (`openthai_md`)**:
   - แปลงภาพเป็น Base64 Data URL และส่ง Prompt มาตรฐานของสถาปัตยกรรม Nemotron-Parse:
     `</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>`
   - ใช้ `repetition_penalty: 1.1`, `top_k: 1`, `skip_special_tokens: false` เพื่อให้ได้ทั้งข้อความ Markdown, ตาราง HTML และพิกัด `<x_...><y_...><class_...>`
3. **กลุ่ม General / Thai VLMs (`vllm_vision`)**:
   - **Typhoon OCR 2**: ใช้ User Prompt ฉบับเต็มของ `typhoon-ai/typhoon-ocr2-2b` ให้สกัด Layout เป็น JSON object เดียว (`bbox`, `category` ใน 13 หมวดหมู่, `text`: `figure` เป็น `""`, `formula` เป็น LaTeX, `table` เป็น HTML, อื่นๆ เป็น Markdown, คงข้อความเดิมตามลำดับการอ่านจริง) พร้อม `repetition_penalty: 1.05`, `--mm-processor-kwargs` (`2048`–`16777216` px) และปิด thinking (`enable_thinking: false`)
   - **Qwen3.6-35B-A3B & OpenThai 2.0 Qwen3.8-27B**: ใช้ System/User Prompt แบบ **Strict Verbatim OCR** กำชับให้อ่านทุกคำ ตัวเลข เครื่องหมายวรรคตอน และเซลล์ในตารางตามลำดับการอ่านจริง โดยสั่งจัดรูปแบบตารางเป็น HTML `<table>...</table>` หรือ Markdown table เพื่อคงโครงสร้างแถว/คอลัมน์, ห้ามสรุป แปล หรือละข้อความ, ปิด thinking (`enable_thinking: false`), และตั้ง per-model `request_timeout_s: 600.0` วินาที/หน้า

---

## 5. ขั้นตอน Post-processing และ Canonical Normalization

เพื่อให้การเทียบความแม่นยำระหว่างโมเดลที่ตอบเป็น **Plain Text**, **Markdown**, **HTML Table**, **LaTeX Table**, หรือ **JSON Layout** มีมาตรฐานเดียวกัน ระบบประมวลผล 2 ขั้นตอนดังนี้ ([engines.py](file:///c:/Users/narawit.s/dev/benchmark/ocr_benchmark/engines.py) และ [normalize.py](file:///c:/Users/narawit.s/dev/benchmark/ocr_benchmark/normalize.py)):

### 5.1 Adapter Post-processing (ต่อโมเดล)
- **Tesseract 5**: ดึงกล่องข้อความระดับคำมาจัดเรียงลำดับการอ่านใหม่จาก **บน-ลง-ล่าง** และ **ซ้าย-ไป-ขวา** (`sort_ocr_boxes_reading_order` / `join_reading_order_lines`) โดยจัดกลุ่มบรรทัดเดียวกันด้วยเกณฑ์ระยะห่างแกน Y ไม่เกิน `max(0.5 * median_box_height, 8.0 px)`
- **PaddleOCR PP-StructureV3 / PP-TableMagic**: ดึงผล Markdown ที่มีตาราง `<table>...</table>` จาก `res.markdown["markdown_texts"]` (หรือผสานข้อความนอกตารางกับ `table_res_list[*]["pred_html"]` ในโหมด `table_v2`) สำหรับ Track 2 TEDS พร้อมดึงกล่อง `overall_ocr_res` จัดเรียง reading order เพื่อใช้วาด BBox Overlay
- **OpenThai OCR MD 2.0 / 2.1 / 2.2**: แยกพิกัด `<x_...><y_...>` และ `<class_...>` ออกจากข้อความสำหรับวาด BBox Overlay และแปลง tag แสดงผลให้สะอาด
- **Typhoon OCR 2**: แยกฟิลด์ `text` จาก JSON layout blocks ด้วย [`_salvage_typhoon_json_items`](file:///c:/Users/narawit.s/dev/benchmark/ocr_benchmark/engines.py#L181-L243) (กู้ข้อความจาก object ที่สมบูรณ์และ object สุดท้ายที่ขาดเมื่อชน `max_tokens` พร้อมตัด block ที่วนซ้ำออกอัตโนมัติ) เก็บพิกัดแบบ `norm_1000` (`0–1000`) และรองรับการ clean ซ้ำเมื่อรัน `--re-evaluate`
- **VLM Streaming**: ตัด reasoning block `<think>...</think>` และ outer code fence (` ```...``` `) ออก (กรณีคืนข้อความว่างหรือมีเฉพาะ `figure`/tag ที่ถูก strip จนหมดจะถือเป็น `success = True` โดย `pred_norm = ""`)

### 5.2 Canonical Normalization ก่อนคิดคะแนน (Track 1)
1. **ล้าง Non-text Artifacts**: ลบ tag แทนสัญลักษณ์ที่ไม่ใช่ข้อความ เช่น `[SIGNED]`, `[QRCODE]`, `[ตราครุฑ]`, `[ลายเซ็น]`, `<signature>`, รูป Markdown `![]()`, เส้นจุดไข่ปลาเติมคำ (`...`, `…`) และขีด/ยัติภังค์ซ้ำ (`-`, `—`)
2. **ยุบตาราง (LaTeX / HTML / Markdown Table Flattening)**:
   - ถอดคำสั่ง LaTeX (`\textbf{}`, `\multicolumn`, `\multirow`, `\hline`, math `$...$` ฯลฯ) และ HTML tags
   - เชื่อมบรรทัดย่อยภายในเซลล์เดียวกันไม่ให้ขาดคำ
   - **Adaptive Grid Order** เปรียบเทียบข้อความทั้งหน้าจากการอ่านตารางตามแถว (`row_major`), ตามคอลัมน์ (`col_major`) และแบบอ่านหัวตารางก่อนแล้วตามคอลัมน์ (`header_col_major`) รวมถึงตัวเลือกที่เชื่อมข้อความในเซลล์ด้วยช่องว่างแล้วอ่านตามแถว จากนั้นเลือกข้อความที่มี Levenshtein distance ด้วย RapidFuzz ต่ำที่สุดเมื่อเทียบกับ Ground Truth ของหน้านั้น
   - การใช้ Ground Truth เลือกลำดับช่วยลดผลของความต่างด้านทิศทางการอ่านเมื่อโมเดลอ่านเนื้อหาในเซลล์ได้ครบ ค่า CER ที่ได้จึงเป็น **optimistic bound** สำหรับโมเดลที่สร้างตาราง ภายใต้ชุดลำดับที่ทดลอง ลำดับที่เลือกใช้เฉพาะ Track 1 ส่วน Track 2 ตรวจโครงสร้างจากตารางที่โมเดลส่งออกโดยตรง
3. **ปรับมาตรฐานอักขระไทย (Thai Unicode Canonicalization)**:
   - แปลงเป็น **Unicode NFC**
   - รวมสระอำที่ถูกแยก (`\u0e4d\u0e32` → `\u0e33`)
   - ลบ zero-width characters (`\u200b`, `\u200c`, `\u200d`, `\ufeff`, `\u2060`) และยุบช่องว่าง/ขึ้นบรรทัดใหม่ให้เป็น single space

---

## 6. ตัวชี้วัดการประเมินผล 2 แกน (Two-Track Evaluation Metrics)

อ้างอิงจาก [metrics.py](file:///c:/Users/narawit.s/dev/benchmark/ocr_benchmark/metrics.py) และ [report.py](file:///c:/Users/narawit.s/dev/benchmark/ocr_benchmark/report.py):

### แกนที่ 1: ความแม่นยำการอ่านข้อความ (Text Recognition Accuracy)
- **Micro CER (%)**: $\frac{\sum \text{char\_edits}}{\max(\sum \text{gt\_chars}, 1)} \times 100$ (วัดระดับ corpus รวมทั้ง 100 หน้า) และ **Raw CER (%)** (เทียบก่อน strip markup)
- **Char Accuracy (%)**: $\max\left(0, 1 - \frac{\sum \text{char\_edits}}{\max(\sum \text{gt\_chars}, \sum \text{pred\_chars}, 1)}\right) \times 100$
- **Micro Thai WER (%)** และ **Word F1 (%)** คำนวณจากคำที่ตัดด้วย `pythainlp.tokenize.word_tokenize(..., engine="newmm")` โดยใช้ Word Levenshtein distance จาก RapidFuzz และ Word Multiset F1 ที่ไม่ขึ้นกับลำดับคำ เวอร์ชันทั้งสองแพ็กเกจถูกล็อกใน `requirements.txt` และบันทึกพร้อมเวลาประเมินแบบ UTC ใน `models[].evaluation_metadata` ของ `leaderboard.json` การ merge เก็บข้อมูลจากต้นทางของแต่ละโมเดล ส่วน `metadata` ระดับรายงานจะแสดงเวอร์ชันเมื่อทราบและตรงกันทุกโมเดล ถ้าเวอร์ชันต่างกันหรือผลเดิมไม่ระบุเวอร์ชัน ค่าระดับรายงานจะเป็น `null`
- **การแยกข้อความตกหล่นจริง (`True Deletions`) ออกจากข้อความสลับตำแหน่ง (`Relocated Chars`)**: ใช้ 4-gram index จับคู่ท่อนข้อความที่ `delete` กับ `insert` เพื่อแยกกรณีโมเดลอ่านข้อความครบแต่เรียงลำดับ block ต่างจาก GT ออกจากการตกหล่นจริง
- **Completeness Ratio & Recall Warning**: สัดส่วนความยาว `pred_chars / gt_chars` พร้อมธงเตือนเมื่อ `completeness < 0.85` (สำหรับหน้าที่ `gt_chars >= 20`)

### แกนที่ 2: ความแม่นยำโครงสร้างตาราง (Table Structure Accuracy)
- **TEDS (%)** และ **TEDS-Struct (%)**: คำนวณ Zhang-Shasha Tree Edit Distance จาก **ผลดิบที่โมเดลสร้างออกมาโดยตรง (ห้าม pre-normalize หรือเติมช่องว่างก่อนคำนวณ)** เพื่อลงโทษโครงสร้างที่เพี้ยนตามสัดส่วนจริง เฉพาะหน้าที่มีตารางใน Ground Truth (หาก Ground Truth เป็นข้อความแบน จะแสดง `N/A`)
- **Unified 2D Grid Validation Across Formats (HTML / LaTeX / Markdown)**: แปลงตารางทุกฟอร์แมตเข้าสู่โมเดลกริด 2 มิติเดียวกันโดยกระจาย `colspan` / `rowspan` ให้ครบ และแยกวัด 4 ระดับ (แถวที่ล้นความกว้างเป้าหมายจะถูกติด flag `row_overflow` โดยไม่เติมช่องให้เงียบๆ):
  - **`Valid%` / `Parse%`** (`table_parse_validity_pct` / `table_parse_pct`) วัดสัดส่วนตารางที่ผ่านตัวแยกตามฟอร์แมตและได้อย่างน้อยหนึ่งแถว ตาราง LaTeX ที่ว่างจะได้ 0% แม้คำสั่งเปิดและปิดครบ ค่านี้ใช้ดูรายละเอียดการ parse
  - **`Render%`** วัดสัดส่วนตารางที่ parse ผ่าน มีความกว้างเป้าหมาย (`target_cols`) และไม่มีแถวล้นหรือเซลล์จาก span ทับกัน LaTeX ใช้ column spec เมื่อระบุได้ ส่วน HTML ใช้ `<colgroup>` / `<col>` เมื่อมี ตัวตรวจกริดใช้ความกว้างของแถวเพื่ออนุมานค่าเมื่อไม่มีการระบุ ค่านี้แสดงในตารางสรุปหลัก
  - **`Grid-strict%`** วัดสัดส่วนตารางที่ผ่าน Render และเติมกริดครบตามความกว้างเป้าหมายทุกแถวหลังขยาย span โดยไม่มี `rowspan` ยื่นเกินแถวสุดท้าย
  - **`RowCons%`** วัดสัดส่วนแถวที่เติมความกว้างเป้าหมายได้พอดีและไม่มี span ทับกันในแต่ละตาราง แล้วเฉลี่ยโดยให้น้ำหนักเท่ากันต่อตาราง ตารางที่ parse ไม่ผ่านมีค่า 0%
- **ตัวหารของคะแนนกริด** คือจำนวนตารางที่ตรวจพบในผลลัพธ์ของแต่ละโมเดล รวมบล็อกตารางที่ parse ไม่ผ่าน หากโมเดลส่งเฉพาะข้อความ เช่น Tesseract ค่า Parse, Render, Grid-strict และ RowCons จะแสดง `-` และมีค่า `null` ใน JSON คะแนนกริดคำนวณแยกต่อโมเดล หากหน้าเดียวกันมีตารางใน GT การไม่ส่งตารางยังได้ TEDS เป็น 0 เพื่อสะท้อนโครงสร้างที่ขาดไป ส่วนหน้า GT แบบข้อความล้วนจะมี TEDS เป็น `N/A`
- **หมายเหตุสำหรับงานปลายน้ำ (`to_dataframe_grid`)**: การปรับขนาดกริดให้เป็นสี่เหลี่ยมผืนผ้าพร้อม metadata แถวล้น ใช้เฉพาะตอนส่งออกเข้า DataFrame/Excel เท่านั้น ไม่นำมาปนใน `TEDS` หรือ `Grid-strict%`

### แกนความเร็วและทรัพยากร (Speed & Resource Efficiency)
- **Per-page Latency (รายงานเฉพาะ `p95`)**: `latency_p95_ms` / `latency_p95_s` ต่อหน้า และ `ttft_p95_ms` (Time-to-First-Token สำหรับ VLM แบบ streaming)
- **System throughput** วัดหน้าที่สำเร็จต่อวินาทีในรอบแยก (`throughput_pages_per_sec`) ค่า `avg_decode_tps` เป็นอัตราการสร้าง tokens และมีหน่วยคนละแบบ
- **Resource & Storage**: Peak RAM/VRAM ที่ใช้งานจริง (รองรับการอ่านค่า per-process compute apps และแสดง `GB Unified` สำหรับสถาปัตยกรรม Unified Memory อย่าง GB10), เวลาโหลด weights (`pull_time_s`), เวลาพร้อมเสิร์ฟ (`load_ready_time_s`), และพื้นที่ดิสก์ที่ลบคืนหลังจบโมเดล (`purged_freed_gb`)

### กติกาตัวหารสำหรับหน้า Timeout/Error, JSON ขาดท้าย และหน้าข้อความว่าง
อ้างอิงจาก `evaluate_page` และ `aggregate_model_metrics` ใน [metrics.py](file:///c:/Users/narawit.s/dev/benchmark/ocr_benchmark/metrics.py):

1. **หน้า Timeout / Error (`success = False`)**:
   - **Track 1 (`Micro CER`, `Thai WER`, `Char Acc`, `Word F1`)**: **นับรวมในตัวหารทั้งหมด (`pages`)** โดยบังคับ `pred_norm = ""` ทำให้ `char_edits = len(gt_norm)`, `true_deletions = len(gt_norm)`, `word_edits = len(gt_tokens)`, `completeness_ratio = 0.0` (เมื่อ `gt_chars > 0`) และติดธง `recall_warning = True`
   - **Track 2** หากหน้านั้น GT มีตาราง จะได้ `teds = 0.0` และนับใน `gt_table_pages` ส่วนคะแนนกริดใช้ตัวหารเป็นจำนวนตารางจากผลลัพธ์ จึงไม่มีตารางจากหน้านี้เข้าร่วมคำนวณ
   - **Speed & Latency**: `latency_p95_ms`, `ttft_p95_ms`, `avg_decode_tps` คำนวณจากเฉพาะหน้าที่สำเร็จ (`succeeded`) ยกเว้นกรณีล้มเหลวทุกหน้าจึงใช้ `pages`; ส่วน `pages_per_min` / `pages_per_day` ใช้ `len(succeeded) / total_inference_s` (ตัวเศษนับเฉพาะหน้าที่สำเร็จ แต่ตัวหารรวมเวลาจริงที่เสียไปกับหน้า timeout ด้วย)
2. **หน้า JSON ขาด / ตัดท้าย (เช่น ชน `max_tokens`)**:
   - หากตอบกลับมาก่อน timeout ถือเป็น `success = True` และเข้าตัวหารทุกตัวเหมือนหน้าปกติ โดยข้อความส่วนที่หายไปหลังจุดตัดจะถูกนับเป็น `true_deletions` และลด `completeness_ratio` ลง
3. **หน้าคืนข้อความว่าง (`pred_raw = ""` หรือถูก strip จน `pred_norm = ""`)**:
   - เมื่อไม่มี error/timeout หน้านี้เป็น `success = True` และนับใน Track 1, `latency_p95_ms` และตัวเศษของ `pages_per_min` หาก `gt_chars > 0` จะได้ `cer = 100%` และ `completeness = 0.0` หาก `gt_chars == 0` จะได้ `cer = 0%` และ `completeness = 1.0` สำหรับ Track 2 เงื่อนไขของ TEDS ขึ้นกับ GT และคะแนนกริดขึ้นกับจำนวนบล็อกตารางที่ตรวจพบในผลดิบ

### การแสดงผล Visual Diff และ Document Overlay
- **Diff PNG / HTML** ([visualizer.py](file:///c:/Users/narawit.s/dev/benchmark/ocr_benchmark/visualizer.py)): ใช้ฟอนต์ที่รองรับทั้งไทยและอังกฤษ (`Loma.otf` / `Waree.ttf` / `Garuda.ttf`) เป็นลำดับแรก และแบ่งท่อนข้อความตามคลัสเตอร์อักขระเพื่อไม่ให้ตัดผ่ากลางสระหรือวรรณยุกต์ไทย
- **Document Bounding-Box Overlay** ([bbox_overlay.py](file:///c:/Users/narawit.s/dev/benchmark/ocr_benchmark/bbox_overlay.py)): ใช้พิกัดจริงจากโมเดล (กรณีโมเดลคืน `pred_boxes`) หรือใช้ OpenCV ตรวจจับก้อนหมึกบนเอกสารเป็นตัวสำรองสำหรับโมเดลที่ไม่คืนพิกัด (หมายเหตุ: หน้าตารางที่มีเส้นขอบเชื่อมต่อทั้งหน้าอาจถูกกรองเป็นก้อนใหญ่ก้อนเดียวได้)

---

## 7. เทียบ RTX A2000 กับ DGX Spark ด้วยชุดทดสอบเดียวกัน

ใช้ [config กลาง](../configs/ocr_models_a2000_dgx.yaml) สำหรับ OpenThai MD 2.0, 2.1, 2.2 และ Typhoon OCR 2 ชุดนี้เลือกโมเดลที่เหมาะกับการเริ่มทดสอบบน A2000 12 GB และใช้รายการเดียวกันบน Spark โมเดล BF16 ขนาดใหญ่ใน config หลักให้วัดเป็นชุดแยกตามเครื่องที่รองรับ

ทุกโมเดลใน config กลางใช้ BF16, context 8,192 tokens, output สูงสุด 4,096 tokens, temperature 0, eager mode และรูปหนึ่งภาพต่อคำขอ Typhoon ใช้เพดาน 1,048,576 พิกเซลเหมือนกันทั้งสองเครื่อง ปิด prefix caching และ multimodal processor cache เพื่อให้การส่งภาพซ้ำในรอบ throughput ยังวัดภาระประมวลผลภาพ ใช้ `--hardware-profile none` ทั้งสองเครื่องเพื่อคง prompt, preprocessing และ concurrency เดิม ค่า `gpu-memory-utilization=0.80` เป็นสัดส่วนของหน่วยความจำแต่ละเครื่องและตัวเปิด container อาจปรับลดตามหน่วยความจำว่าง จึงควรเก็บ log การ clamp ไว้กับผล

### 7.1 เตรียม runtime ให้ตรงกัน

บนทั้งสองเครื่อง ใช้ Git commit เดียวกันและทำงานจากโฟลเดอร์ repo เลือก vLLM release เดียวกันที่รองรับทั้ง amd64 และ arm64 แล้วใช้ NVIDIA driver ที่รองรับ CUDA ของอิมเมจ หากต้องเปลี่ยน base image ให้เลือก build ของสถาปัตยกรรมเครื่องที่ยังใช้เวอร์ชัน vLLM และ Transformers ตรงกัน จากนั้นตรวจเวอร์ชันจริงก่อนเริ่มวัด

```bash
bash scripts/ocr/setup_node.sh --role vllm-worker
source .venv-ocr/bin/activate
set -a
source .env
set +a

git rev-parse HEAD
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
docker image inspect --format '{{.Id}} {{.Architecture}}' "${VLLM_DOCKER_IMAGE:-ocr-vllm-spark:latest}"
docker run --rm --gpus all "${VLLM_DOCKER_IMAGE:-ocr-vllm-spark:latest}" \
  python3 -c 'import torch, transformers, vllm; print(vllm.__version__, transformers.__version__, torch.__version__, torch.version.cuda)'
python -c 'from importlib.metadata import version; print(version("rapidfuzz"), version("pythainlp"))'
```

### 7.2 ล็อก revision ของโมเดลและชุดเอกสารที่เครื่องเดียว

ทำขั้นตอนนี้ครั้งเดียวบนเครื่องที่เข้าถึง Hugging Face เริ่มจากโฟลเดอร์ข้อมูลที่ยังไม่มี `dataset_100` หรือ Ground Truth overrides คำสั่งจะแปลง tag หรือ branch ของทุกโมเดลเป็น commit SHA แล้วเก็บ config ที่ล็อกแล้วพร้อม manifest, ภาพ PNG และรายการ SHA-256

```bash
set -euo pipefail
DATA=ocr_benchmark_data/a2000_dgx
mkdir -p "$DATA"
test ! -e "$DATA/dataset_100"
test ! -e "$DATA/gt_overrides.json"

python - "$DATA" <<'PYTHON'
import json
import re
import sys
from pathlib import Path

import yaml
from huggingface_hub import HfApi

data = Path(sys.argv[1])
config = yaml.safe_load(Path("configs/ocr_models_a2000_dgx.yaml").read_text())
api = HfApi()
for model in config["models"]:
    revision = api.model_info(model["hf_repo_id"], revision=model["revision"]).sha
    if not revision or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise SystemExit(f"Cannot resolve revision for {model['name']}")
    model["revision"] = revision
(data / "locked_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
PYTHON

python run_ocr_benchmark.py --config "$DATA/locked_config.json" \
  --hardware-profile none --prepare-dataset-only

python - "$DATA/dataset_100/sample_manifest_100.json" <<'PYTHON'
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
samples = manifest["samples"]
assert manifest["sample_seed"] == 42 and len(samples) == 100
assert len({sample["doc_id"] for sample in samples}) == 100
assert all(sample["human_verified"] is True for sample in samples)
assert all(Path(sample["image_path"]).is_file() for sample in samples)
print("Frozen 100 unique, human-verified pages.", manifest["config_counts"])
PYTHON

(
  cd "$DATA"
  find locked_config.json dataset_100 -type f -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
)
tar -czf a2000-dgx-inputs.tar.gz -C "$DATA" locked_config.json dataset_100 SHA256SUMS
```

ส่ง `a2000-dgx-inputs.tar.gz` ไปอีกเครื่อง แล้วแตกในโฟลเดอร์เดียวกันจาก root ของ repo ทั้งสองเครื่องต้องตรวจ checksum ก่อนรัน โฟลเดอร์นี้ใช้เฉพาะชุดเปรียบเทียบ และงดแก้ Ground Truth ระหว่างการทดลอง

```bash
set -euo pipefail
DATA=ocr_benchmark_data/a2000_dgx
mkdir -p "$DATA"
# รันสองบรรทัดนี้เฉพาะเครื่องปลายทาง
test ! -e "$DATA/dataset_100"
tar -xzf a2000-dgx-inputs.tar.gz -C "$DATA"
# ตรวจทั้งสองเครื่อง
(cd "$DATA" && sha256sum -c SHA256SUMS)
test ! -e "$DATA/gt_overrides.json"
```

### 7.3 รันทั้งสองเครื่องแล้วแยกอ่านสามผลวัด

ตั้ง `NODE=a2000` บน RTX A2000 และ `NODE=dgx` บน DGX Spark ใช้หมายเลข `REP` เดียวกันสำหรับการรันคู่กัน แต่แต่ละรอบใช้ run ID ใหม่เพื่อให้วัดเวลาครบทุกหน้า ปล่อยให้ preflight ผ่านทุกโมเดลและรันช่วงที่ GPU ว่างใกล้เคียงกัน

```bash
set -euo pipefail
NODE=a2000                 # เปลี่ยนเป็น dgx บน Spark
REP=01
DATA=ocr_benchmark_data/a2000_dgx
CFG="$DATA/locked_config.json"
OUT=ocr_benchmark_outputs/a2000_dgx
RUN="fair-${NODE}-${REP}"

(cd "$DATA" && sha256sum -c SHA256SUMS)
test ! -e "$DATA/gt_overrides.json"
test ! -e "$OUT/$RUN"
python run_ocr_benchmark.py --config "$CFG" --hardware-profile none --all-models --preflight

python run_ocr_benchmark.py --config "$CFG" --hardware-profile none --all-models \
  --run-id "$RUN" --instance-tag "$NODE" \
  --speed-mode both --throughput-pages 100 2>&1 | tee "${RUN}.log"
(cd "$DATA" && sha256sum -c SHA256SUMS)

python - "$OUT/$RUN/leaderboard.json" <<'PYTHON'
import json
import sys
from pathlib import Path

leaderboard_path = Path(sys.argv[1])
report = json.loads(leaderboard_path.read_text(encoding="utf-8"))
assert report["sample_size"] == 100 and len(report["models"]) == 4
for model in report["models"]:
    metrics = model["metrics"]
    assert metrics["evaluated_pages"] == 100
    assert metrics["speed_mode"] == "both" and metrics["effective_concurrency"] == 1
    assert metrics["throughput_concurrency"] == 2 and metrics["throughput_pages_per_sec"] is not None
    print(model["model"]["name"], metrics["succeeded_pages"], metrics["throughput_pages"])

# Remove the node-local server key from the generated report before transferring the bundle.
for model in report["models"]:
    model["model"].pop("api_key", None)
leaderboard_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PYTHON

python run_ocr_benchmark.py --config "$CFG" --run-id "$RUN" --export-run "$RUN.tar.gz"
```

| ผลที่ต้องรายงาน | ใช้ข้อมูลจาก | วิธีอ่านใน `leaderboard.json` |
|---|---|---|
| **Accuracy** | Predictions ของ 100 หน้าในรอบ `c=1` | `micro_cer`, `micro_thai_wer`, `avg_teds`, `avg_teds_struct` พร้อม `gt_table_pages` และ paired CI |
| **Latency p95** | รอบ `c=1` หลัง warmup 2 หน้า | `latency_p95_ms` คู่กับ `succeeded_pages` และ `failed_pages` เพื่อเห็นหน้าที่ timeout/error |
| **System throughput** | ส่ง 100 หน้าเดิมซ้ำเป็นรอบ inference แยกที่ `c=2` ขณะโมเดลยังโหลดอยู่ | `throughput_pages_per_sec` และ `throughput_pages` ซึ่งเป็นจำนวนหน้าที่สำเร็จจาก 100 หน้า |

ใช้ `--speed-mode both` เพื่อให้ช่วง throughput วัดคำขอ OCR แยกจากการคำนวณคะแนนและการเขียน checkpoint ค่า accuracy กับ latency มาจากคำขอ serial ชุดเดียวกัน แต่ latency วัดจากเวลาที่ adapter บันทึกต่อหน้า ส่วน throughput ใช้เวลาจริงของรอบที่สอง ไม่รวมช่วงโหลดโมเดลและการสร้าง diff ใช้ฟิลด์ `throughput_*` จาก leaderboard สำหรับผลนี้ โดย `Pages/day` ในบรรทัดสรุป CLI ยังมาจากรอบ serial สำหรับผลสรุปควรรันซ้ำอย่างน้อย 3 คู่แล้วรายงานค่ากลางและช่วงของ p95 กับ pages/sec พร้อมจำนวนหน้าที่สำเร็จ

### 7.4 รวมผลสำหรับรายงาน

นำ bundle ทั้งสองของรอบเดียวกันมาที่เครื่องเดียว แล้วใช้ manifest check ตามค่าเริ่มต้น แต่ละรอบมี model tag แยกตาม node จึงเห็นโมเดลเดียวกันสองแถว

```bash
CFG=ocr_benchmark_data/a2000_dgx/locked_config.json
python run_ocr_benchmark.py --config "$CFG" --run-id fair-pair-01 \
  --merge-runs fair-a2000-01.tar.gz fair-dgx-01.tar.gz
```

ผลอยู่ใน `ocr_benchmark_outputs/a2000_dgx/fair-pair-01/` เวลาเปรียบเทียบให้จับคู่ชื่อโมเดลเดียวกันระหว่าง `@a2000` กับ `@dgx` แยกตามรอบ สำหรับการหากำลังสูงสุดของแต่ละเครื่อง ให้ทำชุดทดลองแยกที่ปรับ concurrency ตาม hardware และรายงานว่าเป็นผลของ deployment ที่ปรับแล้ว

ถ้าต้องการไฟล์แยกสำหรับเทียบใน spreadsheet ใช้คำสั่งนี้จาก root ของ repo

```bash
python - ocr_benchmark_outputs/a2000_dgx/fair-pair-01 <<'PYTHON'
import csv
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
models = json.loads((run / "leaderboard.json").read_text(encoding="utf-8"))["models"]
tables = {
    "accuracy": ("micro_cer", "micro_thai_wer", "avg_teds", "avg_teds_struct", "gt_table_pages"),
    "latency": ("effective_concurrency", "latency_p95_ms", "succeeded_pages", "failed_pages"),
    "throughput": ("throughput_concurrency", "throughput_pages_per_sec", "throughput_pages"),
}
for name, fields in tables.items():
    with (run / f"{name}.tsv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(("model", "node", *fields))
        for item in sorted(models, key=lambda row: row["model"]["name"]):
            spec = item["model"]
            writer.writerow((spec["base_model_name"], spec["instance_tag"], *(item["metrics"][key] for key in fields)))
PYTHON
```

ค่า CER, WER และ TEDS ใน TSV เป็นสัดส่วน ให้คูณ 100 เมื่อต้องการแสดงเป็นเปอร์เซ็นต์
