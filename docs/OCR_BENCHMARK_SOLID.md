# OCR Benchmark — หน้าที่ของไฟล์ตามหลัก SOLID และผลต่อการประเมิน

อ้างอิงโค้ด OCR ใน workspace ณ 14 ธันวาคม 2569 บนฐาน commit `0ed7ae0` ครอบคลุมโมดูล OCR ทุกไฟล์ รวม CLI, config, runtime, telemetry ที่ใช้ร่วมกับ LLM, tests และเอกสารผลที่เกี่ยวข้อง บรรทัดที่ระบุว่า **ฉบับใน workspace** อธิบายการแก้ที่ยังไม่อยู่ใน commit นี้

ในเอกสารนี้ **Eval** คือการเลือกภาพและ GT (ground truth), สร้าง prediction, คิดคะแนน และกำหนดตัวหาร ส่วน **Result** คือคะแนน ความเร็ว หรือหลักฐานที่ถูกบันทึกและแสดงในรายงาน

| หลัก | วิธีอ่านใน codebase นี้ |
|---|---|
| **S · Single Responsibility** | แยกเหตุผลที่ต้องแก้ไฟล์ เช่น เปลี่ยนวิธีคิดคะแนนที่ metrics หรือเปลี่ยนรูปแสดงผลที่ visualizer |
| **O · Open/Closed** | เพิ่มโมเดลด้วย config หรือ postprocessor ตามจุดขยายที่มีอยู่ |
| **L · Liskov Substitution** | สลับ adapter ได้เมื่อรักษาสัญญาเดียวกันของผล OCR รวมความหมายของ success, เวลา และพิกัด |
| **I · Interface Segregation** | ให้ผู้เรียกใช้เฉพาะข้อมูลที่ต้องใช้ เช่น scorer ใช้ข้อความกับ GT ส่วน overlay ใช้กรอบและตำแหน่ง |
| **D · Dependency Inversion** | ผูกลำดับการรันกับสัญญากลาง เช่น `OCREngineAdapter` และ `OCRPagePrediction` การสร้าง adapter จริงอยู่ที่ factory |

ตัวอักษรในตารางระบุหลักที่เห็นได้ในไฟล์หรือจุดที่ควรตรวจเพิ่ม ส่วน config, script และเอกสารใช้ S เพื่ออธิบายขอบเขตของงานที่รับผิดชอบ

## เส้นทางจากอินพุตถึงผล

```mermaid
flowchart LR
  CLI["CLI / UI"] --> RUN["runner.py"]
  CFG["Config + hardware profile"] --> RUN
  DATA["dataset.py · ภาพและ GT"] --> RUN
  RUN --> ENG["engines.py · Inference"]
  ENG --> PP["postprocessors.py"]
  PP --> RUN
  RUN --> M["metrics.py"]
  M --> N["normalize.py · table_parser.py · _editdist.py"]
  M --> CK["predictions.jsonl / checkpoints"]
  CK --> REPORT["report.py · Leaderboard / Markdown"]
  CK --> VIS["visualizer.py · Diff / Overlay"]
  CK --> OFF["Re-evaluate / Export / Merge"]
  OFF --> REPORT
```

## 1. จุดเข้าและการกำหนดการทดสอบ

| ไฟล์ | หน้าที่และหลัก SOLID | ผลต่อ Eval | ผลต่อ Result |
|---|---|---|---|
| [run_ocr_benchmark.py](../run_ocr_benchmark.py) | **S** รับ CLI arguments เลือกโมเดลและ dispatch ไปยัง prepare, preflight, run, re-evaluate, export, merge หรือ UI | `--limit`, `--backend`, `--hardware-profile`, `--speed-mode` และ `--throughput-pages` กำหนดเงื่อนไขของรอบ | `--run-id`, output dir และ instance tag ใช้แยกชุด artifacts และชื่อรุ่นในรายงาน |
| [ocr_benchmark/__init__.py](../ocr_benchmark/__init__.py) | **I** เปิด public API แบบ lazy import | ผู้เรียก import เฉพาะจุดเข้าที่ต้องใช้ | มีผลต่อการโหลดโมดูล ไม่มีการคิดคะแนนโดยตรง |
| [ocr_benchmark/config.py](../ocr_benchmark/config.py) | **S/O** นิยาม `OCRBenchmarkConfig` และ `OCRModelSpec` โหลด YAML/JSON ขยาย environment variables ผสาน hardware overlay และติด instance tag | กำหนด prompt, weights/revision, preprocessing options, decoding, timeout และ concurrency ที่ engine ได้รับ | ค่า spec ที่ส่งให้ runner ใช้ระบุเงื่อนไขของแต่ละโมเดลใน leaderboard เปรียบเทียบ speed ข้ามเครื่องต้องตรวจค่าหลัง overlay |
| [configs/ocr_models.yaml](../configs/ocr_models.yaml) | **S/O** catalog หลัก 10 โมเดล พร้อมพารามิเตอร์ชุดข้อมูลและ runtime | เปลี่ยน prompt, revision, resize หรือเพดาน token ได้ทั้งเนื้อหาที่ OCR ออกและเวลาสร้างผล | เปลี่ยนชุดโมเดล คะแนน ความเร็ว และจำนวนหน้าที่จบได้ |
| [configs/ocr_models.json](../configs/ocr_models.json) | **S** catalog JSON คู่กับ YAML ใช้เลือกโดยตรงหรือเป็น fallback เมื่อไม่มี PyYAML | หากสองไฟล์คลาดกัน การรันคำสั่งเดียวกันต่าง environment อาจใช้ค่าคนละชุด | ผลควรอ้าง config และ spec ที่โหลดจริง |
| [configs/ocr_models_a2000.yaml](../configs/ocr_models_a2000.yaml) | **S** preset เฉพาะ A2000 สำหรับ OpenThai OCR Markdown 2.2 | กำหนดการรันแบบเจาะรุ่นบนเครื่องเป้าหมาย | ใช้อธิบายผล A2000 ของ preset นี้ |
| [configs/ocr_models_a2000.json](../configs/ocr_models_a2000.json) | **S** preset A2000 แบบ JSON คู่กับ YAML | เป็นอินพุตอีกทางของ loader จึงควรตรวจค่า effective config เมื่อใช้ผลร่วมกัน | มีผลต่อ provenance ของรอบ A2000 |
| [configs/ocr_models_a2000_dgx.yaml](../configs/ocr_models_a2000_dgx.yaml) | **S** config กลาง OpenThai Markdown 2.0–2.2 และ Typhoon OCR 2 สำหรับ A2000/DGX Spark | ตั้งเงื่อนไขร่วมและระบุให้ใช้ `--hardware-profile none` ทั้งคู่ | ใช้เทียบ paired accuracy, p95 ที่ c=1 และ throughput ที่ concurrency เดียวกันเมื่อภาพและ weights ตรงกัน |
| [configs/hardware_profiles.yaml](../configs/hardware_profiles.yaml) | **S/O** overlay สำหรับ DGX Spark, A2000 12 GB, VRAM 24 GB และ CPU | override ค่าตั้งตามเครื่อง เช่น concurrency และ vLLM arguments | ทำให้ latency, throughput และอัตราล้มเหลวเปลี่ยนได้ หาก override กระทบ context หรือ decoding ก็อาจเปลี่ยนคะแนนด้วย |
| [configs/hardware_profiles.json](../configs/hardware_profiles.json) | **S** overlay คู่แบบ JSON | loader ใช้โดยตรงหรือเป็น fallback ของ YAML ตาม environment | ค่าที่ต่างจาก YAML ทำให้ผลชื่อ profile เดียวกันอ้างคนละเงื่อนไขได้ |
| [ocr_benchmark/dataset.py](../ocr_benchmark/dataset.py) | **S** โหลด dataset, คัด `human_verified`, สุ่มแบ่งชั้น, cache PNG/manifest, จัดการ GT override และ fingerprint | ระบุว่าหน้าใดเข้า eval และใช้ GT ข้อความ/ตารางอะไร ความยากของตัวอย่างและความถูกต้องของ GT ส่งผลกับคะแนนทุกโมเดล | `sample_manifest_100.json` ใช้ตรวจ resume และ merge โดย fingerprint รวม dataset ID, ลำดับ `doc_id`, หมวด/split และ GT แต่ไม่ได้แฮชไบต์ภาพ |
| [requirements.txt](../requirements.txt) | **S** ประกาศ dependency ของ project โดยล็อก `pythainlp==5.4.0` และ `rapidfuzz==3.14.7` | การตัดคำและ edit distance ทำซ้ำได้ภายใต้เวอร์ชันที่ล็อก เวอร์ชัน runtime อื่นยังควรบันทึกแยก | report อ่านเวอร์ชันจริงที่ติดตั้ง ฉบับใน workspace เพิ่ม `hf-xet` ให้เส้นทางดาวน์โหลดโมเดล |

## 2. การสร้าง prediction การให้คะแนน และการเก็บหลักฐาน

| ไฟล์ | หน้าที่และหลัก SOLID | ผลต่อ Eval | ผลต่อ Result |
|---|---|---|---|
| [ocr_benchmark/runner.py](../ocr_benchmark/runner.py) | **S/D** ประสาน prepare, warmup, inference, eval, checkpoint, telemetry, throughput และ purge ผ่านโมดูลเฉพาะทาง รวม offline re-evaluate/แก้ GT | `latency` และช่วง eval ของ `both` ใช้ c=1 และ `both` รันวัด throughput แยกหลังจากนั้น เมื่อ re-evaluate จะอ่านผลที่เก็บไว้แล้วส่งเข้าสู่ postprocessor/scorer | บันทึก prediction และคะแนนรายหน้า แยก throughput stats จาก p95 หลัก เก็บ diagnostics ของ Qwen 27B เมื่อ adapter ส่ง raw text มา พร้อมสร้าง leaderboard และ diff |
| [ocr_benchmark/engines.py](../ocr_benchmark/engines.py) | **L/I/D** นิยาม `OCREngineAdapter`, `OCRPagePrediction` และ factory สำหรับ vLLM, OpenThai Markdown, Tesseract, Akson, Docling, Paddle และ mock | แปลง request/response ของแต่ละ backend ให้ scorer ได้ข้อความและสถานะในรูปเดียวกัน การจัด reading order, resize และ stream handling เปลี่ยน prediction ได้ | ส่ง latency, TTFT, decode TPS, bbox และ error ส่วน Qwen 27B เก็บ raw text, `finish_reason`, `token_usage` และธง completion เพื่อแยกกรณีผลขาด |
| [ocr_benchmark/postprocessors.py](../ocr_benchmark/postprocessors.py) | **O/L** registry ของ postprocessor กลาง แยก plain OCR, Nemotron/OpenThai, Typhoon JSON, VLM ทั่วไป, structured Markdown และ Paddle HTML | ต่างโมเดลใช้วิธีถอด wrapper, กู้ JSON หรือคงตารางตามรูปแบบผล ส่วน `table_capable` กำหนดสิทธิ์ได้ TEDS และ offline ใช้ raw เมื่อมี | เปลี่ยน `prediction`, `pred_boxes`, CER/WER/TEDS และสถานะ N/A ได้ ต้องอ่านผลพร้อมชื่อ profile ที่ใช้ |
| [ocr_benchmark/normalize.py](../ocr_benchmark/normalize.py) | **S** รวมกติกาทำความสะอาด Unicode ไทย ช่องว่าง markup และ OCR artifacts | การรวมสระอำ/ลบ zero-width และปรับ markup เปลี่ยนอักขระหรือขอบเขตคำก่อนเทียบ ใช้กับข้อความ GT และ prediction ตามเส้นทางของ scorer | ส่งผลต่อ `gt_norm`/`pred_norm`, CER, CER-NoSpace, WER และข้อความที่ diff แสดง |
| [ocr_benchmark/table_parser.py](../ocr_benchmark/table_parser.py) | **S/I** แปลง HTML, LaTeX และ Markdown เป็น `ParsedTable`/กริดร่วม ตรวจ span/overflow, คลี่ข้อความ และคำนวณ tree edit distance | Track 1 ใช้ Adaptive Grid Order เลือก candidate ที่ใกล้ GT ที่สุดจากลำดับที่รองรับ Track 2 เปรียบเทียบ tree ก่อน canonicalization สำหรับ TEDS/TEDS-Struct และหลัง canonicalization สำหรับ TEDS-Norm | มีผลโดยตรงต่อ CER บนหน้าตาราง, TEDS ทั้งสามแบบ, Parse/Render/Grid-strict/RowCons และจำนวนตารางที่พบ |
| [ocr_benchmark/_editdist.py](../ocr_benchmark/_editdist.py) | **S/I** เป็นจุดเรียก RapidFuzz Levenshtein สำหรับ distance และ opcodes | ใช้เกณฑ์เดียวกันใน character/word edit distance และการเลือก table order | มีผลต่อ CER, CER-NoSpace, WER และชนิด edit ที่เก็บใน diff โดย opcodes อาจเปลี่ยนการแจกแจงข้อผิดพลาดแม้ระยะรวมเท่ากัน |
| [ocr_benchmark/metrics.py](../ocr_benchmark/metrics.py) | **S** นิยาม page/model metrics, วัด edit และการตกหล่น, รวมคะแนน/ความเร็ว และ paired bootstrap | Micro CER = ผลรวม edits ÷ ผลรวม GT chars ส่วน WER ใช้ PyThaiNLP `newmm` คะแนนตารางอิง GT และ capability ส่วน latency p95 ใช้ชุดหน้าที่เข้าเกณฑ์ | เป็นแหล่งค่าคะแนนใน JSON/Markdown/UI รวม `latency_sample_pages`, `stream_interrupted_pages`, `max_tokens_pages` และช่วงความเชื่อมั่น |
| [ocr_benchmark/checkpoint.py](../ocr_benchmark/checkpoint.py) | **S** เขียนผลรายหน้าลง JSONL, บันทึก snapshot และ commit index, โหลดหน้าที่สำเร็จสำหรับ resume | ข้อมูลเดิมที่มี `success` ใช้ต่อได้และหน้าล้มเหลวมีโอกาสถูกขอใหม่เมื่อ resume โดย runner ตรวจ manifest/setting ก่อนใช้ผลเดิม | `predictions.jsonl`, `checkpoints.json` และ `commits_index.json` ใช้ตรวจย้อนกลับ ส่วนไฟล์ `speed_telemetry.json` อยู่ใน path ที่ checkpoint กำหนดและ runner เขียน |
| [ocr_benchmark/report.py](../ocr_benchmark/report.py) | **S** รวม payload, ขอ paired bootstrap จาก metrics และแปลงเป็น `leaderboard.json`/`benchmark_report.md` | คำนวณช่วงความเชื่อมั่นจาก record ที่จับคู่ตามเอกสาร ส่วน page scoring อยู่ที่ metrics | Track 1 เรียง Micro CER แล้ว p95 เมื่อคะแนนเสมอ Track 2 เรียง TEDS, TEDS-Norm แล้ว CER รายงาน N/A ตาม eligibility และบันทึก timestamp/เวอร์ชันแพ็กเกจ |
| [ocr_benchmark/merge.py](../ocr_benchmark/merge.py) | **S** export .tar.gz, ตรวจ manifest/ผลรายหน้า, ย้าย artifact path และสร้างรายงานรวม | โหมดปกติตรวจว่าตัวอย่างและ GT ตรงกัน การ merge นำคะแนนเดิมมารวมโดยไม่รัน inference และผ่อนการตรวจได้ด้วย `--allow-partial-manifest` | รักษา metadata ต้นทางและใช้ชื่อโมเดลเป็นคีย์ของ leaderboard จึงควรใช้ instance tag แยก A2000/Spark ฉบับใน workspace ลบ `api_key` จาก model entries ของ leaderboard ตอน export |

## 3. Runtime และทรัพยากร

| ไฟล์ | หน้าที่และหลัก SOLID | ผลต่อ Eval | ผลต่อ Result |
|---|---|---|---|
| [ocr_benchmark/hardware.py](../ocr_benchmark/hardware.py) | **S** ตรวจระบบ, GPU, VRAM/หน่วยความจำรวม และ resolve ชื่อ profile | ผลตรวจอาจเปลี่ยน profile และ memory guard ที่ใช้ | ระบุ hardware ในรายงานเพื่ออ่าน p95 และ throughput ตามเครื่องจริง |
| [ocr_benchmark/lifecycle.py](../ocr_benchmark/lifecycle.py) | **S/D** ดาวน์โหลด weights, ตั้ง cache, เปิด/รอ vLLM Docker, ปรับ args ตามหน่วยความจำ และคืนพื้นที่ | weights/revision และ server arguments เป็นอินพุตจริงของ inference ปัญหา permission หรือ readiness failure อาจหยุดโมเดลก่อน eval | มีผลต่อเวลา pull/load, ขนาด/พื้นที่คืน และโมเดลที่รันสำเร็จ ฉบับใน workspace แยก Hub/Xet cache และปรับ SDK/CLI fallback |
| [ocr_benchmark/preflight.py](../ocr_benchmark/preflight.py) | **S** ตรวจ HF repo, dependency, Docker/CUDA/vLLM และหน่วยความจำก่อนรัน | ใช้ระบุ blocker ก่อนเริ่ม inference | ผล preflight แยกสาเหตุด้าน environment ออกจากคะแนน accuracy |
| [llm_benchmark/monitor.py](../llm_benchmark/monitor.py) | **S** ตัวเก็บ CPU/RAM/GPU samples และประเมิน bottleneck ที่ OCR ใช้ร่วมกับ LLM | เก็บทรัพยากรประกอบการรัน | สร้าง resource summary และ bottleneck label ซึ่งเป็นการวินิจฉัยตามค่าที่สังเกต |
| [docker/ocr/Dockerfile.vllm.spark](../docker/ocr/Dockerfile.vllm.spark) | **S** ประกอบ vLLM worker image สำหรับ Spark | runtime และ kernel ที่ใช้มีผลต่อ readiness, memory และ inference | เปลี่ยน latency, throughput หรือจำนวนคำขอที่สำเร็จได้ |
| [docker/ocr/Dockerfile.pipelines.spark](../docker/ocr/Dockerfile.pipelines.spark) | **S** ประกอบ image สำหรับ OCR pipeline และ Python runtime บน Spark | กำหนดเวอร์ชันไลบรารีและ provider ที่ local engines ใช้ | พฤติกรรม engine, GPU/CPU path และความเร็วขึ้นกับ image ส่วน ฉบับใน workspace ติดตั้ง `hf-xet` เพิ่ม |
| [docker/ocr/docker-compose.ocr.yml](../docker/ocr/docker-compose.ocr.yml) | **S** ตั้ง service UI, network และ mount สำหรับการรันผ่าน container | กำหนด endpoint, runtime environment และ path ที่ service มองเห็น | มีผลต่อการเข้าถึง run directory และความพร้อมของ UI/worker |
| [scripts/ocr/setup_dgx_spark.sh](../scripts/ocr/setup_dgx_spark.sh) | **S** ตั้ง environment และตรวจความเข้ากันได้ของ Docker images สำหรับ Spark | เป็นขั้นเตรียม runtime และ dependencies | ใช้ไล่สาเหตุ readiness และ runtime mismatch ระหว่างรอบ |
| [scripts/ocr/setup_node.sh](../scripts/ocr/setup_node.sh) | **S** เตรียม compute ตาม role เช่น host venv, vLLM worker และ pipeline worker | role ที่เลือกกำหนดซอฟต์แวร์และ runtime ที่พร้อมใช้ | มีผลต่อความพร้อมของการรันแบบแยกเครื่อง ฉบับใน workspace เพิ่มการติดตั้ง `hf-xet` ใน host environment |
| [scripts/ocr/run_all_ephemeral.sh](../scripts/ocr/run_all_ephemeral.sh) | **S** wrapper เรียก CLI จาก pipeline container ด้วย catalog หลัก ทุกโมเดล 100 หน้า และ `--auto-git-commit` | ยึด input และ defaults ตาม CLI/config และ ใช้ flags ที่กำหนดจาก script | ผลอยู่ใน run artifacts และอาจสร้าง Git commit ตามที่ flag กำหนด |
| [scripts/ocr/connect_ocr_tunnel.ps1](../scripts/ocr/connect_ocr_tunnel.ps1) | **S** เชื่อม UI บน compute ผ่าน SSH tunnel | มีผลต่อช่องทางควบคุม/ตรวจงานผ่านเว็บ | ทำให้เปิดดู dashboard และผลได้จากเครื่องผู้ใช้ |

## 4. การแสดงผล การตรวจย้อนหลัง และเอกสาร

| ไฟล์ | หน้าที่และหลัก SOLID | ผลต่อ Eval | ผลต่อ Result |
|---|---|---|---|
| [ocr_benchmark/visualizer.py](../ocr_benchmark/visualizer.py) | **S/I** แปลง normalized text, opcodes และ metrics เป็น HTML/PNG diff และคัด worst-k | รับผลจาก scorer สำหรับวาดภาพ | font, clipping และ marker อย่าง `[ตก:…]` มีผลต่อการตีความภาพ ให้ดู JSONL เมื่อต้องการข้อความที่โมเดลส่งมาจริง |
| [ocr_benchmark/bbox_overlay.py](../ocr_benchmark/bbox_overlay.py) | **S** แปลง bbox จาก model/ตัวตรวจภาพเป็นพิกัด pixel และวาด overlay | ใช้จับคู่ตำแหน่งกับข้อความในขั้นวิเคราะห์ | สีกรอบเป็นหลักฐานตำแหน่งโดยประมาณ การจับคู่กล่องไม่ได้ใช้เป็นสูตร CER |
| [ocr_benchmark/_png.py](../ocr_benchmark/_png.py) | **S** encode/decode PNG สำหรับทางเลือกสำรองของเครื่องมือภาพ | รองรับการอ่านและเรนเดอร์ภาพในเส้นทางวิเคราะห์ | มีผลต่อความพร้อมของ PNG diff/overlay |
| [ocr_benchmark/ui/__init__.py](../ocr_benchmark/ui/__init__.py) | **I** export controller และตัวเริ่ม HTTP server | เปิดจุดเข้าจาก Python สำหรับงาน UI | ส่งผลต่อการเข้าถึง interface |
| [ocr_benchmark/ui/server.py](../ocr_benchmark/ui/server.py) | **S/D** ให้ API, ควบคุม run/pause/resume และส่งคำขอ re-evaluate/แก้ GT ไปยัง runner | endpoint แก้ GT เปลี่ยนข้อมูลอ้างอิงและเรียกคำนวณใหม่ ส่วน endpoint เปิดดูผลอ่าน artifact/สร้าง diff | leaderboard, commits, page diff และมุมมองเทียบรายหน้าใช้ข้อมูลจาก run directory |
| [ocr_benchmark/ui/static/index.html](../ocr_benchmark/ui/static/index.html) | **S/I** หน้า UI และ JavaScript สำหรับแสดง leaderboard, diff, progress และฟอร์มแก้ GT | ส่งค่าควบคุมหรือ GT ผ่าน API | ตาราง/กราฟ/N/A เป็น presentation ของผลที่ server ส่งมา |
| [tests/test_ocr_benchmark.py](../tests/test_ocr_benchmark.py) | **L/I** ตรวจสัญญา adapter, postprocess, parser, metrics, provenance, resume/merge และ UI ด้วย test fixtures/mock | จับ regression เช่น empty LaTeX, Tesseract N/A, canonical TEDS และ Qwen completion/latency ส่วนฉบับใน workspace เพิ่มทดสอบ SDK/CLI fallback | ช่วยยืนยันความสอดคล้องของ JSON/report ในกรณีทดสอบ การวัดสมรรถนะจริงต้องใช้ compute run |
| [architecture.md](../architecture.md) | **S** อธิบายภาพรวมและขอบเขตส่วนประกอบ OCR/LLM | ใช้ตามเส้นทางของ input และ inference | ใช้ทำความเข้าใจความสัมพันธ์ของ artifacts |
| [README.md](../README.md) | **S** คู่มือเริ่มต้นและตัวอย่างคำสั่ง | คำสั่งและ flags ที่เลือกมีผลต่อรอบที่ผู้ใช้รัน | ใช้ระบุวิธีเรียก benchmark และตำแหน่งผล |
| [docs/OCR_BENCHMARK_METHODOLOGY.md](OCR_BENCHMARK_METHODOLOGY.md) | **S** ระบุระเบียบวิธี ตัวชี้วัด และแผนเทียบ A2000/Spark | เป็นเอกสารกำกับเงื่อนไขการทดลอง ให้ยึด implementation และ snapshot ของรอบสำหรับกติกาที่เปลี่ยนภายหลัง | ใช้ตีความหน่วย ตัวหาร และความเป็นธรรมของการเทียบข้ามเครื่อง |
| [docs/ocr_postprocessing_and_fair_eval.md](ocr_postprocessing_and_fair_eval.md) | **S** อธิบายการ decouple postprocessors, CER-NoSpace และ raw/canonical table scores | บันทึกเหตุผลของการปรับข้อความและโครงสร้างก่อนคิดคะแนน | ใช้อธิบายความต่างระหว่างผลดิบ โครงสร้างก่อน canonicalization และ TEDS-Norm |
| [docs/A2000_report.md](A2000_report.md) | **S** snapshot ผล `run_a2000_c1` | ใช้เป็นหลักฐานเงื่อนไขของรอบเดิม | ดูตัวเลขตามวิธีวัดและคอลัมน์ที่ใช้ในรอบนั้น |
| [docs/report.md](report.md) | **S** snapshot ผล `run_20261130_080305` | บันทึกตัวอย่างผลก่อนการปรับ scorer ปัจจุบัน | ใช้ตรวจประวัติผลและรูปแบบรายงาน |

## 5. จุดที่ต้องตรวจเมื่อผลเปลี่ยน

| อาการหรือคำถาม | ไฟล์ที่ไล่ตรวจ | สิ่งที่ต้องเทียบ |
|---|---|---|
| CER/WER ขยับทั้งที่ใช้ prediction เดิม | `dataset.py → normalize.py → table_parser.py → metrics.py` | manifest/GT, normalized text, table order, tokenizer และเวอร์ชัน dependency |
| TEDS ต่ำแต่ Render หรือ Grid-strict สูง | `table_parser.py → metrics.py → report.py` | TEDS เทียบตารางกับ GT ส่วนคะแนนกริดใช้ตารางที่ตรวจพบใน prediction โมเดลที่รองรับตารางแต่ส่งตารางไม่ครบอาจได้ TEDS ต่ำแม้ตารางที่ส่งผ่านกริด |
| Tesseract แสดง N/A | `postprocessors.py → metrics.py → report.py` | `table_capable=false` ทำให้ TEDS เป็น N/A และไม่จัดอันดับ Track 2 ส่วนจำนวนตารางที่ตรวจพบกับคะแนนกริดเป็นอีกชุดข้อมูลและแสดงได้เมื่อ parser พบ table markup |
| Qwen 27B วนยาวหรือออกสั้น | `engines.py → postprocessors.py → runner.py → metrics.py` | เทียบ `prediction_raw` กับ `prediction`, ค่า `finish_reason`, `token_usage`, `metrics.completion_issue` และ insertions/deletions รายหน้า |
| p95 ดีขึ้นแต่ความแม่นยำหรือ throughput ลดลง | `engines.py → runner.py → metrics.py` | หน้าที่ติดธง `stream_interrupted`/`max_tokens` ถูกกันออกจาก p95 ส่วน accuracy ยังประเมินตาม `success` และข้อความที่ได้ ขณะที่ตัวเศษ throughput ยังใช้ `success` จึงอาจรวมผลที่ชน token limit หาก adapter ส่งสถานะสำเร็จ |
| p95 เป็น N/A หรือยังมีค่าเมื่อทุกหน้าล้มเหลว | `metrics.py → report.py` | ถ้าทุกหน้าที่วัดได้ถูกคัดเพราะ completion issue จะได้ null/N/A ส่วน legacy fallback ใช้เวลาของทุกหน้าเมื่อทุกหน้าล้มเหลวและไม่มีธงสองชนิดนี้ ตรวจ `latency_sample_pages` คู่กับตัวนับ failure |
| เปลี่ยน parser หรือแก้ GT แล้วต้องการคะแนนใหม่ | `runner.py → postprocessors.py → metrics.py → report.py` | `--re-evaluate` ใช้ predictions และเวลาเดิม จึงสร้างคะแนนใหม่ได้โดยไม่ยิงโมเดลใหม่ และไม่สามารถกู้ raw/usage/finish reason ที่รอบเก่าไม่ได้บันทึก |
| Resume แล้วพบผลจากค่าตั้งเดิม | `dataset.py → runner.py → checkpoint.py` | `run_settings.json` ตรวจ speed mode, backend และ throughput page limit ของโหมด `both` คู่กับ manifest fingerprint ควรใช้ run ID ใหม่เมื่อเปลี่ยน prompt, weights หรือ config โมเดลเพื่อให้ผลรายหน้าใช้เงื่อนไขเดียวกัน |
| ต้องเปรียบเทียบ A2000 กับ Spark | `config.py → dataset.py → runner.py → merge.py` | ใช้ manifest เดียวกันและตรวจไบต์ภาพแยก, model revision/prompt เดียวกัน, แยก tag ตามเครื่อง, ตรวจ effective concurrency และจำนวนหน้าที่สำเร็จในแต่ละ phase |

## 6. SOLID หลังการแยก post-processing

- **S** จุดแยก inference → postprocess → scoring → report ทำให้ติดตามผลที่เปลี่ยนได้ตามชั้น ส่วน `runner.py` ยังรวมวงจร execution, resume, offline eval และ GT editing และ `table_parser.py` รวม parsing, grid validation, canonicalization และ TEDS จึงควรระบุเส้นทางที่ได้รับผลทุกครั้งที่แก้สองไฟล์นี้
- **O** โมเดลที่ใช้ backend เดิมและรูปผลเดิมเพิ่มได้ด้วย config การเพิ่มรูปผลใหม่ใช้ `ModelOutputPostProcessor` และ registry ส่วน backend ใหม่ต้องเชื่อมที่ `create_ocr_engine`
- **L** engine และ postprocessor ต้องรักษาความหมายของ `text`, `boxes`, `success` และหน่วยเวลา ถ้า adapter ประกาศว่าเป็น Plain OCR หรือ table-capable ผิด Track 2 จะเปลี่ยนระหว่าง N/A กับคะแนนที่รวมในอันดับ
- **I** scorer รับข้อความและสัญญาณที่จำเป็น ส่วน bbox ใช้ในชั้นแสดงผล ทำให้เพิ่มข้อมูลภาพหรือ telemetry ได้โดยแยกจากสูตร CER schema ของ JSONL เป็นสัญญาที่ทั้ง resume, UI, merge และ offline eval ใช้ร่วมกัน
- **D** runner ใช้ adapter กลางตอน inference แต่ยัง import factory และบริการ concrete หลายตัว รวมทั้ง helper เฉพาะ Typhoon สำหรับผลเก่า จึงมี abstraction ที่ขอบ engine ขณะที่การเปลี่ยนโครงสร้าง orchestration ยังต้องตรวจเส้นทางใช้งานร่วม

วิธีวิทยาที่อธิบายการเทียบเครื่องอยู่ใน [OCR Benchmark Methodology](OCR_BENCHMARK_METHODOLOGY.md) และตัวอย่างการตีความคะแนนอยู่ใน [Post-processing and Fair Evaluation](ocr_postprocessing_and_fair_eval.md)
