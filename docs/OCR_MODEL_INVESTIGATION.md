# OCR Model Investigation

เอกสารนี้อธิบายโมเดลและ pipeline ทั้ง 10 รายการใน benchmark เอกสารราชการไทย โดยไล่จากภาพที่ส่งเข้าโมเดล รูปแบบผลที่ได้ การแปลงผล ไปจนถึงคะแนนที่รายงาน ค่าตั้งอ้างอิงจาก catalog หลัก ณ commit `59f7863` ส่วนตัวเลขอ้างถึงรายงาน GB10 รอบ `run_spark_100` วันที่ 11 ธันวาคม 2569 ซึ่งใช้ตัวอย่าง 100 หน้าและมี GT ตาราง 42 หน้า ค่า config หรือ evaluator ในรอบอื่นอาจต่างกัน [Catalog หลัก](../configs/ocr_models.yaml) · [วิธีวิทยา](OCR_BENCHMARK_METHODOLOGY.md)

## ภาพรวมโมเดลและรูปแบบผล

| โมเดล | ประเภทและ runtime ตาม config | รูปแบบหลักที่ใช้ประเมิน | Postprocess profile | ประเมิน TEDS |
|---|---|---|---|---|
| `tesseract5-tha` | OCR ตัวพิมพ์ไทยและอังกฤษ · Tesseract CLI/CPU | TSV ระดับคำ → ข้อความและกรอบคำ | `plain_ocr` | N/A |
| `akson-ocr-lite` | OCR เอกสารขนาดเล็ก · AksonOCR/ONNX | Markdown หรือข้อความจาก API/CLI | `structured_md` | ใช่ |
| `openthai-ocr-md-2.0` | Document VLM ตระกูล Nemotron Parse · 0.63B BF16/vLLM | Markdown, ตาราง LaTeX, แท็กตำแหน่งและประเภท | `nemotron_md` | ใช่ |
| `openthai-ocr-md-2.1` | ตระกูลเดียวกัน · weights revision `v2.1.0` | Markdown, ตาราง LaTeX, แท็กตำแหน่งและประเภท | `nemotron_md` | ใช่ |
| `openthai-ocr-md-2.2` | ตระกูลเดียวกัน · weights revision `v2.2.2` | Markdown, ตาราง LaTeX, แท็กตำแหน่งและประเภท | `nemotron_md` | ใช่ |
| `typhoon-ocr-2` | Document layout VLM · 2B BF16/vLLM | JSON layout, ข้อความ Markdown, ตาราง HTML และสูตร LaTeX ตาม prompt | `typhoon_layout_json` | ใช่ |
| `qwen36-35b-a3b-vlm` | VLM อเนกประสงค์แบบ MoE · 35B รวม/A3B active ตามชื่อรุ่น · BF16/vLLM | ถอดข้อความตาม prompt พร้อมตาราง HTML หรือ Markdown | `general_vlm` | ใช่ |
| `docling-easyocr` | Document layout pipeline + ตัวอ่านข้อความ EasyOCR | Markdown และกรอบจากข้อมูลตำแหน่งของ Docling | `structured_md` | ใช่ |
| `paddleocr-ppocrv5-thai` | ตัวตรวจและตัวอ่านข้อความไทย พร้อม pipeline จัด layout/ตาราง | Markdown, ตาราง HTML และ OCR boxes | `paddle_html` | ใช่ |
| `openthai2.0-qwen3.8-27b` | OpenThai สาย Qwen VLM · 27B BF16/vLLM | ข้อความและตาราง HTML หรือ Markdown พร้อมข้อมูลจบคำตอบเมื่อมี | `general_vlm` | ใช่ |

เครื่องหมาย «ใช่» หมายถึง benchmark คาดหวังให้โมเดลสร้างโครงสร้างตารางและจะคิด TEDS เฉพาะหน้าที่มีตารางใน GT ส่วนคอลัมน์รูปแบบผลอธิบายสิ่งที่ adapter รองรับหรือ prompt ขอ ผลจริงอาจขาดบางส่วนตามแต่ละหน้า [Engine adapters](../ocr_benchmark/engines.py) · [Postprocess registry](../ocr_benchmark/postprocessors.py)

## รายโมเดล

### 1. `tesseract5-tha`

- **โมเดลและอินพุต** ใช้ Tesseract 5 กับภาษา `tha+eng` ตาม preset `tessdata_best` เรียก CLI บนภาพรายหน้าด้วย `--oem 1` สำหรับ LSTM และ `--psm 3` สำหรับการแบ่งหน้าอัตโนมัติ ใช้เป็น baseline ข้อความบน CPU
- **การแปลงผล** ขอ TSV จาก CLI ดึงระเบียนระดับคำ (level 5) แล้วจัดกลุ่มด้วย block/paragraph/line ID เพื่อต่อเป็นข้อความ เก็บ bbox แบบ pixel และ confidence สำหรับ overlay เส้นทางสดทำ `strip()` ใน engine ส่วน `plain_ocr` ทำหน้าที่คงข้อความและกล่องสำหรับการประเมินย้อนหลัง
- **ผลต่อการวัด** คำใน TSV ใช้ประกอบข้อความก่อน normalize จากนั้น WER ใช้ tokenizer กลางเหมือนทุกรุ่น สถานะ `table_capable: false` ทำให้ TEDS เป็น N/A แม้ข้อความที่อ่านจากเซลล์ยังมีผลต่อ CER รอบ GB10 ได้ CER 31.30% และ p95 3.00 วินาที [Tesseract](https://github.com/tesseract-ocr/tesseract) · [tessdata_best](https://github.com/tesseract-ocr/tessdata_best) · [Engine](../ocr_benchmark/engines.py#L440)

### 2. `akson-ocr-lite`

- **โมเดลและอินพุต** ใช้ AksonOCR-Lite ของ Remtir ซึ่ง catalog ระบุเป็น ONNX OCR adapter ลองเรียก `aksonocr.ocr(image)` ก่อน เมื่อใช้เส้นทาง CLI จะอ่าน stdout ของ `aksonocr <image>`
- **การแปลงผล** เส้นทางสดใช้สตริงหรือฟิลด์ `markdown` จาก package แล้วตัดช่องว่างหัวท้าย โดยไม่ส่งกรอบใน record จาก adapter นี้ เมื่อ replay โปรไฟล์ `structured_md` ลอก wrapper และคงโครงสร้างตารางที่พบ
- **ผลต่อการวัด** ตารางคะแนนขึ้นกับตารางที่ parser พบใน Markdown/HTML รอบ GB10 ได้ CER 8.35%, TEDS 57.96% และ Grid-strict 100% บนตารางที่พบ จึงควรอ่านความสมบูรณ์ของกริดควบคู่กับความเหมือนกับ GT และจำนวนหน้าที่ตรวจเจอตาราง [AksonOCR-Lite](https://huggingface.co/Remtir/AksonOCR-Lite) · [Engine](../ocr_benchmark/engines.py#L552)

### 3–5. OpenThai OCR Markdown

ทั้งสาม revision เป็น document VLM ขนาด 0.63B ตาม catalog ใช้ repo weights เดียวกันและส่งภาพหนึ่งหน้าผ่าน vLLM แบบ BF16 adapter วาง prompt tokens ก่อนภาพ ขอข้อความ Markdown พร้อมตำแหน่งและประเภทกล่อง โดยตั้ง `skip_special_tokens: false` เพื่อให้แท็กเหล่านี้มาถึง postprocessor ส่วน `top_k: 1`, `temperature: 0` และ `repetition_penalty: 1.1` ใช้ร่วมกันใน catalog หลัก [Weights และ revisions](https://huggingface.co/iapp/OpenThai2.2-OCR-Markdown-20261127) · [Engine](../ocr_benchmark/engines.py#L412)

| โมเดล | Revision | ผล GB10 | สิ่งที่เห็นในรอบนี้ |
|---|---|---|---|
| `openthai-ocr-md-2.0` | `v2.0.0` | CER 5.16%, TEDS 81.62%, p95 6.20 วินาที | p95 ต่ำสุดในสาม revision และ TEDS-Struct 85.64% |
| `openthai-ocr-md-2.1` | `v2.1.0` | CER 5.06%, TEDS 81.79%, p95 6.59 วินาที | CER และ TEDS ดีที่สุดในกลุ่มนี้ตามค่าที่วัดได้ ส่วน Grid-strict อยู่ที่ 56.5% |
| `openthai-ocr-md-2.2` | `v2.2.2` | CER 5.29%, TEDS 78.34%, p95 6.62 วินาที | Thai WER 6.76% ต่ำสุดในรอบ GB10 ขณะที่ TEDS ของรุ่นนี้ต่ำกว่าสอง revision แรก |

`nemotron_md` อ่านคู่แท็กพิกัด `<x_…><y_…>` เป็นกรอบ `norm_1` แล้วแยกออกจากข้อความ แท็กประเภท `<class_…>` ถูกแทนด้วยบรรทัดใหม่ คงข้อความ Markdown และ LaTeX `tabular` ให้ parser อ่าน `\multirow`/`\multicolumn` และการขึ้นบรรทัดในเซลล์ ทั้งสาม revision ใช้ postprocessor และ scorer เดียวกัน จึงควรตรวจ output รายหน้าก่อนอธิบายว่าความต่างของคะแนนเกิดจาก weights หรือพฤติกรรมการรัน [Nemotron postprocessor](../ocr_benchmark/postprocessors.py#L280) · [Table parser](../ocr_benchmark/table_parser.py)

### 6. `typhoon-ocr-2`

- **โมเดลและอินพุต** Typhoon OCR 2 รุ่น 2B ใช้รูปหนึ่งหน้าและ prompt ให้คืน JSON layout ตามลำดับอ่าน บล็อกมี `bbox`, `category`, `text` และกำหนดให้ตารางเป็น HTML ส่วนข้อความทั่วไปเป็น Markdown
- **การแปลงผล** `typhoon_layout_json` แกะ JSON หรือกู้ layout objects และข้อความบางส่วนจาก JSON ที่ถูกตัด โดยข้าม figure/ข้อความว่าง กรองบล็อกที่ข้อความกับพิกัดซ้ำและการซ้ำติดกันตามเงื่อนไข รวมข้อความตามลำดับบล็อกและคง HTML ตาราง พิกัดถูกระบุโหมดตามค่าที่พบ เช่น `norm_1000`
- **ผลต่อการวัด** การกู้ JSON ช่วยให้คะแนนสะท้อนส่วนที่ถอดกลับมาได้ แต่ข้อความหรือตารางที่ยังไม่ครบส่งผลต่อ CER/TEDS รอบ GB10 ได้ CER 3.73%, TEDS 83.59% และ p95 91.18 วินาที การกรองซ้ำของ Typhoon อยู่ในชั้น layout JSON [Typhoon OCR 2](https://huggingface.co/typhoon-ai/typhoon-ocr2-2b) · [Postprocessor](../ocr_benchmark/postprocessors.py#L138)

### 7. `qwen36-35b-a3b-vlm`

- **โมเดลและอินพุต** Qwen3.6-35B-A3B เป็น VLM อเนกประสงค์แบบ mixture of experts benchmark ใช้ BF16, ปิด thinking ใน chat template และ prompt ให้ถอดเอกสารไทยแบบ verbatim พร้อม HTML หรือ Markdown เมื่อพบตาราง
- **การแปลงผล** `general_vlm` ตัดบล็อก `<think>…</think>` ที่ปิดครบและ code fence ชั้นนอก แล้วส่งเนื้อหาและ markup ที่เหลือให้ evaluator ตัว prompt รอบนี้ไม่ได้ขอ bbox
- **ผลต่อการวัด** CER/WER ขึ้นกับข้อความและลำดับอ่านที่โมเดลสร้าง ส่วน TEDS ขึ้นกับทั้งการส่งตารางและโครงสร้างที่ parser อ่านได้ รอบ GB10 ได้ CER 8.90%, TEDS 71.06% และ p95 141.07 วินาที [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) · [General VLM postprocessor](../ocr_benchmark/postprocessors.py#L381)

### 8. `docling-easyocr`

- **Pipeline และอินพุต** ใช้ Docling `DocumentConverter` จัดโครงสร้างเอกสารและ EasyOCR อ่านภาษา `th`/`en` เปิด GPU เมื่อ config อนุญาตและ PyTorch ตรวจพบ CUDA ตัว adapter ล็อกการเรียก converter และ catalog ใช้ concurrency 1
- **การแปลงผล** เส้นทางสดใช้ `export_to_markdown()` ของ Docling และดึงกล่องจาก provenance ของ layout item เมื่อมี ถ้าพิกัดนับจากมุมล่างซ้ายจะกลับแกน Y โดยใช้ความสูงหน้ากระดาษ `structured_md` ใช้ลอก wrapper ในขั้น replay
- **ผลต่อการวัด** คะแนนข้อความวัดจาก Markdown ที่ export สำเร็จ ส่วน TEDS วัดตารางใน Markdown รอบ GB10 ได้ CER 39.15%, TEDS 54.73% และ Grid-strict 100% ในตารางที่พบ เมื่อข้อความขาด ให้เทียบ layout ของ Docling กับ Markdown ก่อนสรุปว่าหายที่ขั้นอ่านอักขระหรือขั้นจัดเอกสาร [Docling](https://github.com/docling-project/docling) · [EasyOCR](https://github.com/JaidedAI/EasyOCR) · [Engine](../ocr_benchmark/engines.py#L609)

### 9. `paddleocr-ppocrv5-thai`

- **Pipeline และอินพุต** ใช้ `PP-OCRv5_server_det` ตรวจตำแหน่งและ `th_PP-OCRv5_mobile_rec` อ่านข้อความไทย ตั้งโหมด `pp_structurev3` สำหรับ layout/ตาราง โดยมี `table_v2` (PP-TableMagic) เป็นทางสำรองตอนเริ่มระบบ Catalog หลักตั้ง CPU และ 8 threads ส่วน adapter ใช้ ONNX Runtime CPU เมื่อเลือก ONNX โดยตรงหรืออยู่โหมด auto แล้วไม่มี Paddle runtime สำหรับ structured modes โค้ดใช้ขอบภาพด้านยาวขั้นต่ำของค่า limit ที่ 1,600 พิกเซล แม้ catalog ระบุ `max_side: 1280`
- **การแปลงผล** PP-StructureV3 ใช้ Markdown จาก pipeline และแนบ `pred_html` เมื่อ Markdown ยังไม่มี HTML table ส่วน `table_v2` คัดกล่องที่จุดศูนย์กลางอยู่ในขอบเขตตารางออกจากข้อความนอกตาราง แล้วจัดบรรทัดกับ HTML ตามแกน Y กล่องที่เกิดจากภาพย่อถูกแปลงกลับตามสเกลเดิม `paddle_html` คง HTML ให้ parser ตรวจ span
- **ผลต่อการวัด** ลำดับบรรทัด/บล็อกและข้อความที่ถูกแทนด้วย HTML มีผลต่อ CER ส่วนการจัดแถว คอลัมน์ และ span มีผลต่อ TEDS และกริด รอบ GB10 ได้ CER 17.36%, TEDS 58.42%, TEDS-Struct 72.59% ควรเช็ก log ว่ารอบนั้นเปิด pipeline ตัวใดจริง [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) · [Engine](../ocr_benchmark/engines.py#L1041)

### 10. `openthai2.0-qwen3.8-27b`

- **โมเดลและอินพุต** เป็น OpenThai สาย Qwen ขนาด 27B ตาม catalog ใช้ vLLM BF16 และ prompt ถอดทุกคำ ตัวเลข เครื่องหมาย และเซลล์จากภาพ ค่าตั้งหลักคือ `temperature: 0`, `max_tokens: 8192`, `repetition_penalty: 1.05`, ปิด thinking และ concurrency 1
- **การแปลงผล** ใช้ `general_vlm` เหมือน Qwen 35B จึงเก็บ HTML/Markdown หลังตัด wrapper และไม่มีตัวกรองข้อความวนซ้ำแบบ Typhoon สำหรับรุ่น 27B adapter เก็บ content ก่อน postprocess ใน `prediction_raw` พร้อม `finish_reason` และ `token_usage` เมื่อ backend ส่งมา
- **ผลต่อการวัด** `finish_reason=length` ถูกติดธง `max_tokens` ส่วน stream ขาดถูกติดธง `stream_interrupted` เมื่อเข้าเงื่อนไขของ adapter ทั้งสองกลุ่มแยกออกจาก p95 ในโค้ดปัจจุบัน ส่วนคะแนนข้อความยังวัดผลที่ได้ตามกติกา `success` จึงเห็นได้ทั้ง insertion จำนวนมากจากการวนซ้ำและ deletion จากคำตอบสั้น รอบ GB10 เดิมได้ CER 25.20%, TEDS 57.23% และ p95 678.98 วินาทีตามกติกาของรายงานต้นทาง [OpenThai Qwen 27B](https://huggingface.co/iapp/openthai2.0-qwen3.8-27b) · [Diagnostics](../ocr_benchmark/engines.py#L245) · [การคัดหน้าเข้ากลุ่ม latency](../ocr_benchmark/metrics.py#L619)

## จากผลของโมเดลถึงคะแนนเดียวกัน

1. **แปลงผลเฉพาะโมเดล** ในรอบสด กลุ่ม vLLM เรียก registry ผ่าน engine โดยตรง ขณะที่ Tesseract, Akson, Docling และ Paddle ดึงข้อความและกรอบใน native engine ก่อนส่งเข้า evaluator ทุกโมเดลส่ง `prediction` ในสัญญากลาง และส่งกล่องหรือผลดิบเมื่อมี เมื่อ `--re-evaluate` ระบบเลือก profile ของโมเดลแล้วอ่าน `prediction_raw` ถ้ามี มิฉะนั้นใช้ `prediction` ที่บันทึกไว้ [Engine adapters](../ocr_benchmark/engines.py) · [Replay postprocessor](../ocr_benchmark/postprocessors.py#L490)
2. **Track 1 · ข้อความ** ปรับ Unicode เป็น NFC รวมสระอำแบบแยก ลบ zero-width characters และยุบ whitespace เมื่อแปลง markup เป็นข้อความจะจัดการ HTML entities, คำสั่ง LaTeX, annotation อย่าง `[SIGNED]`/`[QRCODE]`, เส้นจุดเติมคำ และขีดตามกฎกลาง เลขหน้าและเนื้อหาที่เหลือยังเข้าคะแนน `CER-NoSpace` ตัด whitespace เพิ่มทั้งสองฝั่ง ส่วน Thai WER เปรียบเทียบคำที่ตัดด้วย PyThaiNLP `newmm` [Normalization](../ocr_benchmark/normalize.py) · [Scoring](../ocr_benchmark/metrics.py#L368)
3. **Adaptive Grid Order** parser อ่านตาราง HTML, LaTeX และ Markdown รวมถึง pipe table ไม่มีหัวตามเงื่อนไข จากนั้นเลือกวิธีคลี่ตารางของ prediction ให้ใกล้ GT ทั้งหน้าที่สุดด้วย RapidFuzz ในชุดตัวเลือกตามแถว, ตามคอลัมน์, หัวตารางก่อนแล้วตามคอลัมน์ และตามแถวแบบเชื่อมข้อความด้วยช่องว่าง ผลจึงเป็น optimistic bound ภายใต้ตัวเลือกดังกล่าว และใช้เฉพาะคะแนนข้อความ [Adaptive order](../ocr_benchmark/table_parser.py#L1446)
4. **Track 2 · ตาราง** TEDS เทียบโครงสร้างและข้อความในเซลล์ ส่วน TEDS-Struct เทียบโครงสร้าง ทั้งคู่ใช้ตารางที่ parse แล้วก่อน canonicalization โดย «raw» ใน Track 2 หมายถึงก่อนปรับกริดให้เป็น canonical grid และยังผ่าน adapter ของโมเดลตามปกติ TEDS-Norm ใช้กติกาเดียวกันกับ GT/prediction เช่น ขยาย span และจัดการแถวหัวว่างหรือแถวย่อยตามเงื่อนไข Render/Grid-strict/RowCons ตรวจกริดของตารางที่ตรวจพบ การส่งข้อความล้วนในหน้าที่ GT มีตารางได้ TEDS 0 สำหรับโมเดลแบบ table-capable [Canonicalization และการให้คะแนน](../ocr_benchmark/table_parser.py#L1264) · [กติกาคะแนนกลาง](../ocr_benchmark/metrics.py#L418)

## ตัวอย่างการไล่ผลจริง

- **หน้าตารางไม่มีหัว** regression fixture ของ Qwen 27B หน้า 91 ตรวจพบตาราง 1 ตาราง โดย prediction มี 15 แถวก่อน canonicalization และหลังปรับกริดเหลือ 8 แถวทั้ง prediction/GT คะแนนของ fixture คือ CER 2.61% และ CER-NoSpace 2.20% พร้อม TEDS-Norm-Struct 100% ตัวเลขนี้อธิบายผลของการรู้จักตารางและการปรับกริดในตัวอย่างรายหน้า [Regression test หน้า 91](../tests/test_ocr_benchmark.py#L2791)
- **ผลยาววนหรือสั้นผิดปกติ** เทียบ `prediction_raw → prediction → pred_norm` ใน `predictions.jsonl` ก่อน ถ้าผลดิบวนซ้ำหรือสั้นอยู่แล้วให้ตรวจ `finish_reason`, `token_usage`, insertions และ deletions ถ้าผลดิบมีข้อความครบแต่หายหลังแปลง ให้ไล่ profile และ parsing/normalization ตามจุดที่ข้อความหาย [การเขียน record](../ocr_benchmark/runner.py#L180) · [แผนผังไฟล์และผลกระทบ](OCR_BENCHMARK_SOLID.md)
- **คะแนนเปลี่ยนหลังแก้ evaluator** ใช้ `--re-evaluate` กับ run เดิมเพื่อคำนวณคะแนนจากข้อมูลที่บันทึก เปรียบเทียบ GT, revision ของ scorer และตัวอย่างรายหน้า รอบเดิมที่ไม่มี content ก่อน postprocess หรือ token diagnostics จะยังไม่มีข้อมูลดิบส่วนนี้ให้ตรวจสอบ [Offline re-evaluation](../ocr_benchmark/runner.py#L759)

ตัวเลข GB10 ในเอกสารถอดจาก `[raw]gb10_benchmark_11122026.md` ต่อให้ใช้ชื่อโมเดลเดียวกันควรอ้าง run ID, model revision และค่าตั้งจริงเมื่อเทียบกับ A2000 หรือรอบที่เปลี่ยน evaluator [แนวทางเทียบ A2000 กับ DGX Spark](OCR_BENCHMARK_METHODOLOGY.md)
