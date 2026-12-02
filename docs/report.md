# รายงานผลทดสอบความแม่นยำ 2 แกนและความเร็ว Thai OCR Benchmark (`run_20261130_080305`)

- **ชุดข้อมูล**: `narawit16/thai-govern-test-ocr` (คัดจาก `human_verified` ทั้งหมด `772` หน้า → สุ่มแบบแบ่งชั้น **100 หน้า**)
- **เวลาสร้างรายงาน**: `2026-12-01 08:59:51 UTC`
- **แนวทางการประเมิน (Two-Track)**: ยุบตาราง LaTeX/HTML/Markdown (เชื่อมบรรทัดย่อยในเซลล์ + Adaptive Grid Order) ก่อนคำนวณ Diff และแยกประเมินโครงสร้างตารางด้วย TEDS / Parse Validity
- **เกณฑ์ Latency**: แสดงเฉพาะค่า **`p95`** ต่อหน้าตามที่กำหนด

## แกนที่ 1: ความแม่นยำการอ่านตัวเขียนและความเร็ว (Text Recognition Accuracy vs Speed p95)

| อันดับ | โมเดล | CER (%) | Char Acc (%) | Word F1 (%) | Thai WER (%) | ตกหล่นจริง (True Del) | สลับตำแหน่ง (Reloc) | อ่านเพี้ยน (Sub) | Latency p95 (ms) | TTFT p95 (ms) | Pages/Min | Pages/Day | Peak RAM/VRAM | ลบไฟล์คืนดิสก์ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `openthai-ocr-md-2.0` | **11.55%** | **88.45%** | **94.11%** | 9.74% | 13,708 | 313 | 2,222 | **15440.2** | 1660.6 | 55.8 | 80,398 | 0.0 GB VRAM | ลบแล้ว (2.55 GB) |
| 2 | `openthai-ocr-md-2.1` | **11.68%** | **88.32%** | **95.32%** | 8.84% | 13,245 | 549 | 2,335 | **15942.5** | 2045.5 | 55.5 | 79,941 | 0.0 GB VRAM | ลบแล้ว (2.55 GB) |
| 3 | `qwen36-35b-a3b-vlm` | **11.78%** | **88.22%** | **91.27%** | 14.34% | 11,438 | 442 | 2,716 | **148374.5** | 10314.8 | 5.3 | 7,653 | 0.0 GB VRAM | ลบแล้ว (66.99 GB) |
| 4 | `akson-ocr-lite` | **13.97%** | **86.03%** | **92.60%** | 16.81% | 11,493 | 1,036 | 4,367 | **19934.7** | - | 21.6 | 31,054 | 0.0 GB VRAM | ลบแล้ว (1.49 GB) |
| 5 | `paddleocr-ppocrv5-thai` | **23.50%** | **76.50%** | **81.07%** | 36.96% | 16,302 | 2,441 | 7,890 | **26367.3** | - | 16.0 | 23,056 | 110.9 GB RAM | ลบแล้ว (0.00 GB) |
| 6 | `tesseract5-tha` | **35.53%** | **64.47%** | **70.97%** | 50.83% | 33,639 | 1,862 | 12,398 | **6448.9** | - | 155.4 | 223,729 | 0.0 GB VRAM | ลบแล้ว (0.02 GB) |
| 7 | `typhoon-ocr-2` | **75.09%** | **44.47%** | **51.81%** | 125.99% | 26,041 | 187 | 11,942 | **158520.0** | 7774.6 | 11.2 | 16,123 | 0.0 GB VRAM | ลบแล้ว (4.15 GB) |
| 8 | `docling-easyocr` | **100.00%** | **0.00%** | **0.00%** | 100.00% | 161,500 | 0 | 0 | **3646.4** | - | 0.0 | 0 | 0.0 GB VRAM | ลบแล้ว (0.00 GB) |

## แกนที่ 2: ความแม่นยำโครงสร้างตาราง (Table Structure Accuracy — TEDS & Validity)

| อันดับ | โมเดล | TEDS (%) | TEDS-Struct (%) | หน้าที่ GT มีตาราง | หน้าที่ OCR สร้างตาราง | Table Parse Validity (%) | หมายเหตุ Schema |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | `openthai-ocr-md-2.0` | **71.10%** | 76.30% | 42 | 40 | **70.0%** | วัด TEDS เทียบตาราง GT จริง |
| 2 | `openthai-ocr-md-2.1` | **70.08%** | 74.34% | 42 | 38 | **73.7%** | วัด TEDS เทียบตาราง GT จริง |
| 3 | `qwen36-35b-a3b-vlm` | **26.89%** | 27.85% | 42 | 14 | **71.4%** | วัด TEDS เทียบตาราง GT จริง |
| 4 | `akson-ocr-lite` | **54.67%** | 63.37% | 42 | 33 | **100.0%** | วัด TEDS เทียบตาราง GT จริง |
| 5 | `paddleocr-ppocrv5-thai` | **0.00%** | 0.00% | 42 | 0 | - | วัด TEDS เทียบตาราง GT จริง |
| 6 | `tesseract5-tha` | **0.00%** | 0.00% | 42 | 0 | - | วัด TEDS เทียบตาราง GT จริง |
| 7 | `typhoon-ocr-2` | **59.34%** | 61.24% | 42 | 29 | **100.0%** | วัด TEDS เทียบตาราง GT จริง |
| 8 | `docling-easyocr` | **0.00%** | 0.00% | 42 | 0 | - | วัด TEDS เทียบตาราง GT จริง |

## รายละเอียดแต่ละโมเดลและโฟลเดอร์ภาพไฮไลต์จุดผิด + กรอบสีบนเอกสาร

### `openthai-ocr-md-2.0` (OpenThai OCR Markdown 2.0 (0.63B BF16))
- **แกนที่ 1 (การอ่านข้อความ)**: CER `11.55%` | Char Acc `88.45%` | Word F1 `94.11%` | Thai WER `9.74%` | TrueDel `13,708` | Reloc `313` | Completeness `94.7%` (หน้าข้อความหายผิดปกติ: `13` หน้า)
- **แกนที่ 2 (โครงสร้างตาราง)**: TEDS `71.10%` | พบตาราง `40` หน้า | Table Parse Validity `70.0%`
- **ความเร็วและปริมาณงาน**: Latency p95 **`15440.2 ms`** (`15.44 s`) | Throughput `55.8 pages/min` (**`80,398 pages/day`**) | `1394.8 chars/s`
- **วงจรโหลด/คืนพื้นที่**: Pull `32.2 s` | Load/Ready `76.8 s` | Disk `2.55 GB` | Purged `2.55 GB` (`True`)
- **ทรัพยากรเครื่อง**: CPU avg `7.4%` | RAM peak `86.6 GB` | Bottleneck: `GPU Compute Bound (Healthy Saturation)`
- **โฟลเดอร์รูปไฮไลต์**: `ocr_benchmark_outputs/run_20261130_080305/diff_images/openthai-ocr-md-2_0/all_pages` (10 หน้าที่ผิดเยอะสุด: `ocr_benchmark_outputs/run_20261130_080305/diff_images/openthai-ocr-md-2_0/worst_10`)

### `openthai-ocr-md-2.1` (OpenThai OCR Markdown 2.1 (0.63B BF16))
- **แกนที่ 1 (การอ่านข้อความ)**: CER `11.68%` | Char Acc `88.32%` | Word F1 `95.32%` | Thai WER `8.84%` | TrueDel `13,245` | Reloc `549` | Completeness `95.0%` (หน้าข้อความหายผิดปกติ: `11` หน้า)
- **แกนที่ 2 (โครงสร้างตาราง)**: TEDS `70.08%` | พบตาราง `38` หน้า | Table Parse Validity `73.7%`
- **ความเร็วและปริมาณงาน**: Latency p95 **`15942.5 ms`** (`15.94 s`) | Throughput `55.5 pages/min` (**`79,941 pages/day`**) | `1392.0 chars/s`
- **วงจรโหลด/คืนพื้นที่**: Pull `32.3 s` | Load/Ready `74.7 s` | Disk `2.55 GB` | Purged `2.55 GB` (`True`)
- **ทรัพยากรเครื่อง**: CPU avg `7.3%` | RAM peak `87.4 GB` | Bottleneck: `GPU Compute Bound (Healthy Saturation)`
- **โฟลเดอร์รูปไฮไลต์**: `ocr_benchmark_outputs/run_20261130_080305/diff_images/openthai-ocr-md-2_1/all_pages` (10 หน้าที่ผิดเยอะสุด: `ocr_benchmark_outputs/run_20261130_080305/diff_images/openthai-ocr-md-2_1/worst_10`)

### `qwen36-35b-a3b-vlm` (Qwen3.6-35B-A3B VLM (BF16))
- **แกนที่ 1 (การอ่านข้อความ)**: CER `11.78%` | Char Acc `88.22%` | Word F1 `91.27%` | Thai WER `14.34%` | TrueDel `11,438` | Reloc `442` | Completeness `97.9%` (หน้าข้อความหายผิดปกติ: `5` หน้า)
- **แกนที่ 2 (โครงสร้างตาราง)**: TEDS `26.89%` | พบตาราง `14` หน้า | Table Parse Validity `71.4%`
- **ความเร็วและปริมาณงาน**: Latency p95 **`148374.5 ms`** (`148.37 s`) | Throughput `5.3 pages/min` (**`7,653 pages/day`**) | `136.4 chars/s`
- **วงจรโหลด/คืนพื้นที่**: Pull `541.6 s` | Load/Ready `310.6 s` | Disk `66.99 GB` | Purged `66.99 GB` (`True`)
- **ทรัพยากรเครื่อง**: CPU avg `6.5%` | RAM peak `118.6 GB` | Bottleneck: `System RAM Bound`
- **โฟลเดอร์รูปไฮไลต์**: `ocr_benchmark_outputs/run_20261130_080305/diff_images/qwen36-35b-a3b-vlm/all_pages` (10 หน้าที่ผิดเยอะสุด: `ocr_benchmark_outputs/run_20261130_080305/diff_images/qwen36-35b-a3b-vlm/worst_10`)

### `akson-ocr-lite` (AksonOCR-Lite (Remtir ONNX))
- **แกนที่ 1 (การอ่านข้อความ)**: CER `13.97%` | Char Acc `86.03%` | Word F1 `92.60%` | Thai WER `16.81%` | TrueDel `11,493` | Reloc `1,036` | Completeness `98.0%` (หน้าข้อความหายผิดปกติ: `8` หน้า)
- **แกนที่ 2 (โครงสร้างตาราง)**: TEDS `54.67%` | พบตาราง `33` หน้า | Table Parse Validity `100.0%`
- **ความเร็วและปริมาณงาน**: Latency p95 **`19934.7 ms`** (`19.93 s`) | Throughput `21.6 pages/min` (**`31,054 pages/day`**) | `555.8 chars/s`
- **วงจรโหลด/คืนพื้นที่**: Pull `13.2 s` | Load/Ready `0.0 s` | Disk `0.58 GB` | Purged `1.49 GB` (`True`)
- **ทรัพยากรเครื่อง**: CPU avg `89.1%` | RAM peak `58.5 GB` | Bottleneck: `CPU / Queue Scheduling Bound`
- **โฟลเดอร์รูปไฮไลต์**: `ocr_benchmark_outputs/run_20261130_080305/diff_images/akson-ocr-lite/all_pages` (10 หน้าที่ผิดเยอะสุด: `ocr_benchmark_outputs/run_20261130_080305/diff_images/akson-ocr-lite/worst_10`)

### `paddleocr-ppocrv5-thai` (PaddleOCR PP-OCRv5 Thai)
- **แกนที่ 1 (การอ่านข้อความ)**: CER `23.50%` | Char Acc `76.50%` | Word F1 `81.07%` | Thai WER `36.96%` | TrueDel `16,302` | Reloc `2,441` | Completeness `96.9%` (หน้าข้อความหายผิดปกติ: `8` หน้า)
- **แกนที่ 2 (โครงสร้างตาราง)**: TEDS `0.00%` | พบตาราง `0` หน้า | Table Parse Validity `-`
- **ความเร็วและปริมาณงาน**: Latency p95 **`26367.3 ms`** (`26.37 s`) | Throughput `16.0 pages/min` (**`23,056 pages/day`**) | `411.2 chars/s`
- **วงจรโหลด/คืนพื้นที่**: Pull `0.0 s` | Load/Ready `0.0 s` | Disk `0.00 GB` | Purged `0.00 GB` (`True`)
- **ทรัพยากรเครื่อง**: CPU avg `41.6%` | RAM peak `110.9 GB` | Bottleneck: `Unknown / Remote GPU (No local nvidia-smi)`
- **โฟลเดอร์รูปไฮไลต์**: `ocr_benchmark_outputs/run_20261130_080305/diff_images/paddleocr-ppocrv5-thai/all_pages` (10 หน้าที่ผิดเยอะสุด: `ocr_benchmark_outputs/run_20261130_080305/diff_images/paddleocr-ppocrv5-thai/worst_10`)

### `tesseract5-tha` (Tesseract 5 (tha+eng, tessdata_best))
- **แกนที่ 1 (การอ่านข้อความ)**: CER `35.53%` | Char Acc `64.47%` | Word F1 `70.97%` | Thai WER `50.83%` | TrueDel `33,639` | Reloc `1,862` | Completeness `89.8%` (หน้าข้อความหายผิดปกติ: `27` หน้า)
- **แกนที่ 2 (โครงสร้างตาราง)**: TEDS `0.00%` | พบตาราง `0` หน้า | Table Parse Validity `-`
- **ความเร็วและปริมาณงาน**: Latency p95 **`6448.9 ms`** (`6.45 s`) | Throughput `155.4 pages/min` (**`223,729 pages/day`**) | `3508.1 chars/s`
- **วงจรโหลด/คืนพื้นที่**: Pull `0.0 s` | Load/Ready `0.0 s` | Disk `0.02 GB` | Purged `0.02 GB` (`True`)
- **ทรัพยากรเครื่อง**: CPU avg `86.7%` | RAM peak `52.3 GB` | Bottleneck: `CPU / Queue Scheduling Bound`
- **โฟลเดอร์รูปไฮไลต์**: `ocr_benchmark_outputs/run_20261130_080305/diff_images/tesseract5-tha/all_pages` (10 หน้าที่ผิดเยอะสุด: `ocr_benchmark_outputs/run_20261130_080305/diff_images/tesseract5-tha/worst_10`)

### `typhoon-ocr-2` (Typhoon OCR 2 (2B BF16))
- **แกนที่ 1 (การอ่านข้อความ)**: CER `75.09%` | Char Acc `44.47%` | Word F1 `51.81%` | Thai WER `125.99%` | TrueDel `26,041` | Reloc `187` | Completeness `149.3%` (หน้าข้อความหายผิดปกติ: `22` หน้า)
- **แกนที่ 2 (โครงสร้างตาราง)**: TEDS `59.34%` | พบตาราง `29` หน้า | Table Parse Validity `100.0%`
- **ความเร็วและปริมาณงาน**: Latency p95 **`158520.0 ms`** (`158.52 s`) | Throughput `11.2 pages/min` (**`16,123 pages/day`**) | `407.5 chars/s`
- **วงจรโหลด/คืนพื้นที่**: Pull `44.7 s` | Load/Ready `94.9 s` | Disk `4.15 GB` | Purged `4.15 GB` (`True`)
- **ทรัพยากรเครื่อง**: CPU avg `8.6%` | RAM peak `103.2 GB` | Bottleneck: `GPU Compute Bound (Healthy Saturation)`
- **โฟลเดอร์รูปไฮไลต์**: `ocr_benchmark_outputs/run_20261130_080305/diff_images/typhoon-ocr-2/all_pages` (10 หน้าที่ผิดเยอะสุด: `ocr_benchmark_outputs/run_20261130_080305/diff_images/typhoon-ocr-2/worst_10`)

### `docling-easyocr` (Docling + EasyOCR (th+en GPU))
- **แกนที่ 1 (การอ่านข้อความ)**: CER `100.00%` | Char Acc `0.00%` | Word F1 `0.00%` | Thai WER `100.00%` | TrueDel `161,500` | Reloc `0` | Completeness `0.0%` (หน้าข้อความหายผิดปกติ: `100` หน้า)
- **แกนที่ 2 (โครงสร้างตาราง)**: TEDS `0.00%` | พบตาราง `0` หน้า | Table Parse Validity `-`
- **ความเร็วและปริมาณงาน**: Latency p95 **`3646.4 ms`** (`3.65 s`) | Throughput `0.0 pages/min` (**`0 pages/day`**) | `0.0 chars/s`
- **วงจรโหลด/คืนพื้นที่**: Pull `3.4 s` | Load/Ready `0.0 s` | Disk `0.00 GB` | Purged `0.00 GB` (`True`)
- **ทรัพยากรเครื่อง**: CPU avg `7.9%` | RAM peak `58.3 GB` | Bottleneck: `Queue / Client Concurrency / Network Bound`
- **โฟลเดอร์รูปไฮไลต์**: `ocr_benchmark_outputs/run_20261130_080305/diff_images/docling-easyocr/all_pages` (10 หน้าที่ผิดเยอะสุด: `ocr_benchmark_outputs/run_20261130_080305/diff_images/docling-easyocr/worst_10`)