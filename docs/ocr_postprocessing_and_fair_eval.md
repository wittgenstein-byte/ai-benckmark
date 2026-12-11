# รายงานสถาปัตยกรรม Post-Processing และการประเมินผล OCR อย่างยุติธรรมข้ามโมเดล

## 1. ภาพรวมปัญหา: ทำไมผลลัพธ์ของแต่ละโมเดลถึงเทียบตรง ๆ ไม่ได้

โมเดลทั้ง 10 ตัวในชุดทดสอบ `narawit16/thai-govern-test-ocr` ถูกเทรนมาด้วยสถาปัตยกรรม, prompt, และรูปแบบ output ที่แตกต่างกันโดยสิ้นเชิง หากนำข้อความดิบมาคำนวณ `CER` และ `TEDS` โดยไม่แยกชั้น Post-Processing และไม่ทำให้ตัวเปรียบเทียบเป็นกลางทางฟอร์แมต คะแนนจะสะท้อน **ความต่างของไวยากรณ์ (Format Bias)** มากกว่าความสามารถในการอ่านเอกสารจริง

| ตระกูลโมเดล | รูปแบบ Output ดิบที่โมเดลพ่น | ปัญหาที่พบเมื่อประเมินรวมกันแบบเดิม | โปรไฟล์ที่แยก (`postprocess_profile`) |
|---|---|---|---|
| `openthai-ocr-md-2.0` / `2.1` / `2.2` | Nemotron tags (`<x_..><y_..><class_..>`) + Markdown + LaTeX `tabular`/`longtable` (`\multirow`, `\multicolumn`, `\makecell`) | เดิม `parse_latex_tabular` มียุบแถวย่อย (`logical_groups`) ตั้งแต่ขั้นตอน parse ทำให้ฝั่ง LaTeX ได้เปรียบ Track 1 มากกว่าฝั่ง Markdown/HTML และทำให้จำนวนแถวดิบใน Raw TEDS ต่างจากฟอร์แมตอื่น | `nemotron_md` (`table_capable: true`) |
| `typhoon-ocr-2` | JSON array/object ของ layout (`bbox`, `category`, `text`) มักครอบด้วย ```` ```json ```` และตารางเป็น HTML `<table>` (บางหน้าถูกตัดท้ายจาก `max_tokens` หรือเกิด loop ซ้ำ) | ถ้าไม่แกะ/กู้คืน JSON ก่อน ค่าคีย์ `"bbox"`, `"category"` จะทำลาย `CER` และดึง `<table>` ออกมาคิด `TEDS` ไม่ได้; เมื่อแปลงเป็น HTML ที่มี `rowspan` ก็โดนหัก TEDS เมื่อเทียบกับ GT ที่เป็น Markdown | `typhoon_layout_json` (`table_capable: true`) |
| `openthai2.0-qwen3.8-27b`, `qwen36-35b-a3b-vlm` | Chat VLM อิสระ: อาจมี `<think>...</think>`, code fence (```` ```markdown ````), เลือกพ่น HTML `<table>` หรือ Markdown pipe (รวมถึง **ตารางไร้หัว** ที่ไม่มี `\| --- \|` เมื่อเป็นตารางต่อเนื่องข้ามหน้า) | จากตัวอย่างหน้า 91 ของ `openthai2.0-qwen3.8-27b`: โมเดลอ่านข้อความได้ `Char F1 = 98.83%` แต่เพราะไม่มีบรรทัด `\| --- \|` ระบบเดิมจึงไม่นับเป็นตาราง (`pred_table_count = 0`, `TEDS = 0.00%`) และไม่ยุบแถวย่อยแบบ Y-offset ทำให้ `CER` พุ่งเป็น `12.81%` (`206` edits) แทนที่จะเป็น `2.61%` (`42` edits) | `general_vlm` (`table_capable: true`) |
| `paddleocr-ppocrv5-thai` | ผลจาก `PP-StructureV3` / `TableRecognitionPipelineV2`: JSON + HTML `pred_html` (`<table>`) ผสานกับ text boxes นอกตาราง | ต้องแยกกล่องข้อความในตารางออกจากนอกตารางไม่ให้ซ้ำซ้อน และฝั่ง HTML มี `rowspan`/`colspan` จึงเสียเปรียบเมื่อเทียบกับ GT แบบ Markdown ที่มี dummy header ว่าง | `paddle_html` (`table_capable: true`) |
| `docling-easyocr`, `akson-ocr-lite` | Document Markdown + ตาราง pipe/HTML | เจอปัญหาเดียวกับตระกูล Markdown เรื่องตารางไร้หัวและแถวย่อยแยกบรรทัด รวมถึงการเว้นวรรคภาษาไทยต่างจาก GT | `structured_md` (`table_capable: true`) |
| `tesseract5-tha` | TSV word/line plain text ไม่มี markup ตารางใด ๆ | โมเดลไม่ได้ถูกเทรนให้สร้างโครงสร้างตาราง การเอา `TEDS = 0.00%` ไปจัดอันดับปนกับโมเดลตารางทำให้ภาพรวมแกนที่ 2 บิดเบือน | `plain_ocr` (`table_capable: false`) |

---

## 2. ปัญหาเชิงลึก 5 ประการที่ตรวจพบในการคำนวณคะแนน

1. **Headerless Pipe Table ไม่ถูกตรวจจับ**: ตารางต่อเนื่องจากหน้าก่อนหน้ามักไม่มีหัวตาราง VLM จึงพ่น `| ... |` ต่อกันโดยไม่ใส่ `| --- |` แต่ `_find_md_table_spans` เดิมบังคับให้บรรทัดที่ 2 ต้องเป็น `| --- |` เท่านั้น จึงปัดตกเป็น 0 ตาราง
2. **ความไม่สมมาตรของการยุบแถวย่อย (Sub-row Merging)**: เดิมมีเฉพาะใน `parse_latex_tabular` แต่ไม่มีใน Markdown/HTML เมื่อ VLM พ่น Markdown แยกแถวย่อยตามตำแหน่ง Y ในภาพ (เช่น ตัวเลขอยู่แถวบน ป้ายชื่อพันธุ์อยู่แถวล่าง) จึงโดนลงโทษลำดับข้อความเต็ม ๆ
3. **Dummy Empty Header ใน Markdown GT**: GT ที่เขียนด้วย Markdown สำหรับตารางไร้หัวต้องใส่แถวว่าง `| | | ... |` ไว้เหนือ `| --- |` ซึ่ง `parse_markdown_table` เก็บเป็นแถวข้อมูลจริง ทำให้โมเดล HTML/LaTeX ที่ตอบถูก 100% โดนหักคะแนน TEDS ฟรี
4. **ความไม่เข้ากันของ `rowspan` ข้ามฟอร์แมต**: HTML (`<td rowspan="2">`) และ LaTeX (`\multirow{2}{*}{...}`) แสดงการผสานแถวได้ตรงภาพ แต่ Markdown GT แสดงได้แค่ `rowspan=1` + ช่องว่างแถวถัดไป ทำให้ `_node_rename_cost` คิด penalty ทันที
5. **การเว้นวรรคภาษาไทยและเลขหน้าขอบกระดาษ**: GT บางหน้ามีวรรคกลางคำ (เช่น `ชุด เปรียบเทียบ`, `ห น้ า`) ขณะที่ Document-VLM พิมพ์ติดกันตามหลักภาษา ทำให้เกิด edits จาก whitespace แม้ตัวอักษรถูกต้อง

---

## 3. สถาปัตยกรรม Decoupled Post-Processing (`ocr_benchmark/postprocessors.py`)

แยกขั้นตอนแปลงผลลัพธ์เฉพาะตระกูลโมเดลออกจากตัวคำนวณคะแนนกลางผ่าน `POSTPROCESSOR_REGISTRY` ใน [postprocessors.py](file:///c:/Users/narawit.s/dev/benchmark/ocr_benchmark/postprocessors.py) และกำหนดค่าใน [ocr_models.yaml](file:///c:/Users/narawit.s/dev/benchmark/configs/ocr_models.yaml) / [ocr_models.json](file:///c:/Users/narawit.s/dev/benchmark/configs/ocr_models.json):

- **`apply_model_postprocessor(raw_text, boxes, spec)`**: เรียกใช้ตอนรันสดใน [engines.py](file:///c:/Users/narawit.s/dev/benchmark/ocr_benchmark/engines.py)
- **`reprocess_saved_record(rec, spec)`**: เรียกใช้ตอน `--re-evaluate` หรือแก้ GT ใน [runner.py](file:///c:/Users/narawit.s/dev/benchmark/ocr_benchmark/runner.py) โดยอ่านจาก `prediction_raw` (ถ้ามี) และบันทึก `prediction_raw` เก็บไว้เมื่อผลหลัง post-process เปลี่ยนไป เพื่อให้ทดสอบ/ปรับจูน evaluator ย้อนหลังได้โดย**ไม่ต้องรัน GPU ใหม่**

---

## 4. กติกาการให้คะแนนแบบยุติธรรม (Raw Structure vs Canonical Evaluation)

### 4.1 แกนที่ 1: ข้อความ (`CER` + `CER-NoSpace`)
- **`CER (%)`**: คงการคิดเต็มหน้าตาม GT ทุกส่วน (รวมเลขหน้าขอบกระดาษ) เพื่อให้โมเดลที่อ่านครบทุกจุดยังคงได้เครดิตตามจริง
- **`CER-NoSpace (%)`**: เพิ่มตัวชี้วัดคู่ขนานใน [metrics.py](file:///c:/Users/narawit.s/dev/benchmark/ocr_benchmark/metrics.py) โดยตัด whitespace ทั้งฝั่ง `gt_norm` และ `pred_norm` ก่อนคำนวณ Levenshtein distance และใช้ความยาว GT หลังตัด whitespace เป็นตัวหารใหม่

### 4.2 แกนที่ 2: โครงสร้างตาราง (แยก Raw vs `TEDS-Norm` ชัดเจน)
1. **คงโครงสร้างดิบสำหรับ Raw Metrics (`TEDS`, `TEDS-Struct`, `Render%`, `Grid-strict%`, `RowCons`, `Overflow`)**:
   - ยกเลิกการยุบ `logical_groups` ออกจาก `parse_latex_tabular` เพื่อให้ `ParsedTable.rows` ของทั้ง LaTeX, HTML และ Markdown เป็นโครงสร้างดิบก่อนยุบเหมือนกันทั้งหมด
   - คงข้อกำหนดไม่เติมช่องแถวล้น (`row_overflow`) เงียบ ๆ
2. **Canonical Grid (`canonicalize_table_grid` → `TEDS-Norm (%)` และ Track 1 Flattening)** ใน [table_parser.py](file:///c:/Users/narawit.s/dev/benchmark/ocr_benchmark/table_parser.py):
   - ใช้กฎเดียวกันกับทั้ง **GT และ Prediction** ทุกฟอร์แมต
   - กระจาย `rowspan`/`colspan` เป็น 2D matrix เพื่อให้ `<td rowspan="2">` / `\multirow{2}` สมมูลกับแถว Markdown ที่มีช่องว่างรองรับ
   - ตัดแถวว่างล้วน (รวมถึง dummy empty header เหนือ `| --- |` และแถวคั่นว่าง) โดยเปลี่ยนแถวว่างคั่นกลางและเส้นกฎ LaTeX (`\hline`, `\cline`, `\midrule`) เป็น **merge barrier**
   - เมื่อตารางไม่มี `row_overflow` และไม่มี `span_collision` จะตัดคอลัมน์คั่นว่างล้วน และยุบแถวย่อยแบบอนุรักษนิยมเฉพาะเมื่อไม่มี barrier คั่น:
     - **Rule M1 (Y-offset split)**: แถวบนมีเฉพาะคอลัมน์ตัวเลขฝั่งขวา (`F_a`) และแถวล่างมีเฉพาะคอลัมน์ป้ายฝั่งซ้าย (`F_b`) โดย `max(F_b) < min(F_a)` (ป้องกันไม่ให้หัวกลุ่มที่อยู่ฝั่งซ้ายเหนือแถวตัวเลขถูกยุบรวมผิด)
     - **Rule M2 (Wrapped continuation)**: แถวล่างเป็นข้อความห่อบรรทัดต่อจากแถวบน (`0 not in F_b`, `F_b ⊆ F_a`, ไม่ใช่รายการเลขข้อใหม่ และไม่ใช่ตัวเลขชนตัวเลข)
3. **Plain OCR vs Table-Capable Models** ใน [report.py](file:///c:/Users/narawit.s/dev/benchmark/ocr_benchmark/report.py):
   - โมเดลที่ `table_capable = false` (`tesseract5-tha`) แสดงในตารางแกนที่ 2 เป็นอันดับ `-` และ `N/A (Plain OCR)` (ไม่นำมาจัดอันดับคุณภาพตาราง และไม่คิด TEDS CI) แต่ยังรายงานจำนวนหน้าที่สร้างตารางได้จริง (`0 / 0`)
   - โมเดลที่ `table_capable = true` แต่ตรวจไม่พบตารางบนหน้าที่ GT มีตาราง ยังคงได้ **`0.0`** เพื่อสะท้อนความล้มเหลวในการตรวจจับตาราง

---

## 5. การประเมินผลย้อนหลัง (Offline Re-evaluation)
รันคำสั่งนี้เพื่อคำนวณคะแนนใหม่จาก `predictions.jsonl` เดิมโดยไม่ต้องรันโมเดลซ้ำ:
```bash
docker exec -it -e USER=ocr -e LOGNAME=ocr ocr-benchmark-ui \
  python3 run_ocr_benchmark.py --config configs/ocr_models.yaml \
  --run-id run_spark_100 --re-evaluate
```
