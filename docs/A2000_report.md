# รายงานผลทดสอบความแม่นยำ 2 แกนและความเร็ว Thai OCR Benchmark (`run_a2000_c1`)

- **ชุดข้อมูล**: `narawit16/thai-govern-test-ocr` (คัดจาก `human_verified` ทั้งหมด `772` หน้า → สุ่มแบบแบ่งชั้น **100 หน้า**)
- **เวลาสร้างรายงาน**: `2026-12-04 03:11:27 UTC`
- **แนวทางการประเมิน (Two-Track)**: ยุบตาราง LaTeX/HTML/Markdown (เชื่อมบรรทัดย่อยในเซลล์ + Adaptive Grid Order) ก่อนคำนวณ Diff และแยกประเมินโครงสร้างตารางด้วย TEDS / Parse Validity
- **เกณฑ์ Latency**: แสดงเฉพาะค่า **`p95`** ต่อหน้าตามที่กำหนด

## แกนที่ 1: ความแม่นยำการอ่านตัวเขียนและความเร็ว (Text Recognition Accuracy vs Speed p95)

| อันดับ | โมเดล | CER (%) | Char Acc (%) | Word F1 (%) | Thai WER (%) | ตกหล่นจริง (True Del) | สลับตำแหน่ง (Reloc) | อ่านเพี้ยน (Sub) | Latency p95 (ms) | TTFT p95 (ms) | Pages/Min | Pages/Day | Peak RAM/VRAM | ลบไฟล์คืนดิสก์ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `typhoon-ocr-2` | **3.69%** | **96.31%** | **95.04%** | 7.57% | 2,137 | 209 | 1,324 | **58394.3** | 7514.6 | 2.5 | 3,582 | 11.5 GB VRAM | ลบแล้ว (4.15 GB) |
| 2 | `openthai-ocr-md-2.0` | **5.87%** | **94.13%** | **95.02%** | 8.47% | 4,251 | 367 | 1,922 | **6807.9** | 1609.8 | 14.2 | 20,507 | 6.3 GB VRAM | ลบแล้ว (2.55 GB) |
| 3 | `openthai-ocr-md-2.1` | **6.39%** | **93.61%** | **96.19%** | 7.75% | 4,520 | 644 | 1,846 | **6943.3** | 1579.6 | 14.2 | 20,390 | 6.3 GB VRAM | ลบแล้ว (2.55 GB) |
| 4 | `akson-ocr-lite` | **8.39%** | **91.75%** | **94.03%** | 14.63% | 1,930 | 1,190 | 3,763 | **13223.9** | - | 6.9 | 9,907 | 0.0 GB VRAM | ลบแล้ว (1.49 GB) |
| 5 | `paddleocr-ppocrv5-thai` | **17.44%** | **82.56%** | **81.35%** | 32.05% | 14,564 | 635 | 7,025 | **27075.4** | - | 3.5 | 5,094 | 0.0 GB VRAM | ลบแล้ว (0.94 GB) |
| 6 | `tesseract5-tha` | **29.89%** | **70.11%** | **73.19%** | 49.75% | 19,920 | 1,994 | 13,499 | **2856.6** | - | 39.8 | 57,308 | 0.0 GB VRAM | ลบแล้ว (0.02 GB) |
| 7 | `docling-easyocr` | **38.10%** | **61.90%** | **69.07%** | 50.18% | 45,145 | 1,071 | 7,243 | **8832.2** | - | 14.4 | 20,787 | 11.0 GB VRAM | ลบแล้ว (1.76 GB) |

## แกนที่ 2: ความแม่นยำโครงสร้างตาราง (Table Structure Accuracy — TEDS & Validity)

| อันดับ | โมเดล | TEDS (%) | TEDS-Struct (%) | หน้าที่ GT มีตาราง | หน้าที่ OCR สร้างตาราง | Table Parse Validity (%) | หมายเหตุ Schema |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | `typhoon-ocr-2` | **83.46%** | 86.36% | 42 | 41 | **100.0%** | วัด TEDS เทียบตาราง GT จริง |
| 2 | `openthai-ocr-md-2.0` | **72.15%** | 77.46% | 42 | 40 | **72.5%** | วัด TEDS เทียบตาราง GT จริง |
| 3 | `openthai-ocr-md-2.1` | **70.43%** | 74.31% | 42 | 38 | **76.3%** | วัด TEDS เทียบตาราง GT จริง |
| 4 | `akson-ocr-lite` | **58.20%** | 63.37% | 42 | 33 | **100.0%** | วัด TEDS เทียบตาราง GT จริง |
| 5 | `paddleocr-ppocrv5-thai` | **58.39%** | 72.66% | 42 | 37 | **100.0%** | วัด TEDS เทียบตาราง GT จริง |
| 6 | `tesseract5-tha` | **0.00%** | 0.00% | 42 | 0 | - | วัด TEDS เทียบตาราง GT จริง |
| 7 | `docling-easyocr` | **55.06%** | 69.60% | 42 | 37 | **100.0%** | วัด TEDS เทียบตาราง GT จริง |

## ช่วงความเชื่อมั่น Paired Bootstrap 95% CI (2,000 resamples, เทียบอันดับ 1: `typhoon-ocr-2`)

| อันดับ | โมเดล | CER [95% CI] | ΔCER vs #1 [95% CI] (p-val) | TEDS [95% CI] | ΔTEDS vs #1 [95% CI] (p-val) |
|---:|---|---|---|---|---|
| 1 | `typhoon-ocr-2` | 3.69% [2.77%, 4.85%] | Baseline (#1) | 83.46% [74.99%, 90.57%] | Baseline (#1) |
| 2 | `openthai-ocr-md-2.0` | 5.87% [4.14%, 7.80%] | +2.18% [+0.70%, +3.81%] (p=0.0010) * | 72.15% [62.41%, 81.49%] | -11.31% [-20.26%, -2.79%] (p=0.0080) * |
| 3 | `openthai-ocr-md-2.1` | 6.39% [4.09%, 8.95%] | +2.70% [+0.56%, +5.09%] (p=0.0060) * | 70.43% [59.82%, 80.71%] | -13.03% [-23.42%, -3.69%] (p=0.0040) * |
| 4 | `akson-ocr-lite` | 8.39% [6.26%, 10.56%] | +4.70% [+2.79%, +6.77%] (p=0.0000) * | 58.20% [46.05%, 69.33%] | -25.25% [-35.65%, -15.32%] (p=0.0000) * |
| 5 | `paddleocr-ppocrv5-thai` | 17.44% [14.01%, 21.20%] | +13.74% [+10.49%, +17.55%] (p=0.0000) * | 58.39% [48.05%, 68.61%] | -25.06% [-34.71%, -16.26%] (p=0.0000) * |
| 6 | `tesseract5-tha` | 29.89% [23.95%, 36.06%] | +26.19% [+20.42%, +32.54%] (p=0.0000) * | 0.00% [0.00%, 0.00%] | -83.46% [-90.26%, -75.24%] (p=0.0000) * |
| 7 | `docling-easyocr` | 38.10% [33.98%, 42.77%] | +34.40% [+30.83%, +38.34%] (p=0.0000) * | 55.06% [45.75%, 63.91%] | -28.40% [-37.85%, -19.52%] (p=0.0000) * |

## รายละเอียดแต่ละโมเดลและโฟลเดอร์ภาพไฮไลต์จุดผิด + กรอบสีบนเอกสาร

### `typhoon-ocr-2` (Typhoon OCR 2 (2B BF16))
- **แกนที่ 1 (การอ่านข้อความ)**: CER `3.69%` | Char Acc `96.31%` | Word F1 `95.04%` | Thai WER `7.57%` | TrueDel `2,137` | Reloc `209` | Completeness `99.7%` (หน้าข้อความหายผิดปกติ: `1` หน้า)
- **แกนที่ 2 (โครงสร้างตาราง)**: TEDS `83.46%` | พบตาราง `41` หน้า | Table Parse Validity `100.0%`
- **ความเร็วและปริมาณงาน**: Latency p95 **`58394.3 ms`** (`58.39 s`) | Throughput `2.5 pages/min` (**`3,582 pages/day`**) | `62.6 chars/s`
- **วงจรโหลด/คืนพื้นที่**: Pull `91.0 s` | Load/Ready `0.0 s` | Disk `4.15 GB` | Purged `4.15 GB` (`True`)
- **ทรัพยากรเครื่อง**: CPU avg `6.6%` | RAM peak `14.4 GB` | Bottleneck: `GPU Compute Bound (Healthy Saturation)`
- **โฟลเดอร์รูปไฮไลต์**: `ocr_benchmark_outputs/run_a2000_c1/diff_images/typhoon-ocr-2/all_pages` (10 หน้าที่ผิดเยอะสุด: `ocr_benchmark_outputs/run_a2000_c1/diff_images/typhoon-ocr-2/worst_10`)

### `openthai-ocr-md-2.0` (OpenThai OCR Markdown 2.0 (0.63B BF16))
- **แกนที่ 1 (การอ่านข้อความ)**: CER `5.87%` | Char Acc `94.13%` | Word F1 `95.02%` | Thai WER `8.47%` | TrueDel `4,251` | Reloc `367` | Completeness `98.6%` (หน้าข้อความหายผิดปกติ: `5` หน้า)
- **แกนที่ 2 (โครงสร้างตาราง)**: TEDS `72.15%` | พบตาราง `40` หน้า | Table Parse Validity `72.5%`
- **ความเร็วและปริมาณงาน**: Latency p95 **`6807.9 ms`** (`6.81 s`) | Throughput `14.2 pages/min` (**`20,507 pages/day`**) | `354.2 chars/s`
- **วงจรโหลด/คืนพื้นที่**: Pull `75.5 s` | Load/Ready `49.5 s` | Disk `2.55 GB` | Purged `2.55 GB` (`True`)
- **ทรัพยากรเครื่อง**: CPU avg `1.4%` | RAM peak `9.7 GB` | Bottleneck: `GPU Compute Bound (Healthy Saturation)`
- **โฟลเดอร์รูปไฮไลต์**: `ocr_benchmark_outputs/run_a2000_c1/diff_images/openthai-ocr-md-2_0/all_pages` (10 หน้าที่ผิดเยอะสุด: `ocr_benchmark_outputs/run_a2000_c1/diff_images/openthai-ocr-md-2_0/worst_10`)

### `openthai-ocr-md-2.1` (OpenThai OCR Markdown 2.1 (0.63B BF16))
- **แกนที่ 1 (การอ่านข้อความ)**: CER `6.39%` | Char Acc `93.61%` | Word F1 `96.19%` | Thai WER `7.75%` | TrueDel `4,520` | Reloc `644` | Completeness `98.4%` (หน้าข้อความหายผิดปกติ: `5` หน้า)
- **แกนที่ 2 (โครงสร้างตาราง)**: TEDS `70.43%` | พบตาราง `38` หน้า | Table Parse Validity `76.3%`
- **ความเร็วและปริมาณงาน**: Latency p95 **`6943.3 ms`** (`6.94 s`) | Throughput `14.2 pages/min` (**`20,390 pages/day`**) | `351.6 chars/s`
- **วงจรโหลด/คืนพื้นที่**: Pull `66.1 s` | Load/Ready `29.8 s` | Disk `2.55 GB` | Purged `2.55 GB` (`True`)
- **ทรัพยากรเครื่อง**: CPU avg `1.4%` | RAM peak `9.9 GB` | Bottleneck: `GPU Compute Bound (Healthy Saturation)`
- **โฟลเดอร์รูปไฮไลต์**: `ocr_benchmark_outputs/run_a2000_c1/diff_images/openthai-ocr-md-2_1/all_pages` (10 หน้าที่ผิดเยอะสุด: `ocr_benchmark_outputs/run_a2000_c1/diff_images/openthai-ocr-md-2_1/worst_10`)

### `akson-ocr-lite` (AksonOCR-Lite (Remtir ONNX))
- **แกนที่ 1 (การอ่านข้อความ)**: CER `8.39%` | Char Acc `91.75%` | Word F1 `94.03%` | Thai WER `14.63%` | TrueDel `1,930` | Reloc `1,190` | Completeness `101.9%` (หน้าข้อความหายผิดปกติ: `0` หน้า)
- **แกนที่ 2 (โครงสร้างตาราง)**: TEDS `58.20%` | พบตาราง `33` หน้า | Table Parse Validity `100.0%`
- **ความเร็วและปริมาณงาน**: Latency p95 **`13223.9 ms`** (`13.22 s`) | Throughput `6.9 pages/min` (**`9,907 pages/day`**) | `176.8 chars/s`
- **วงจรโหลด/คืนพื้นที่**: Pull `83.3 s` | Load/Ready `0.0 s` | Disk `0.58 GB` | Purged `1.49 GB` (`True`)
- **ทรัพยากรเครื่อง**: CPU avg `51.5%` | RAM peak `8.5 GB` | Bottleneck: `Queue / Client Concurrency / Network Bound`
- **โฟลเดอร์รูปไฮไลต์**: `ocr_benchmark_outputs/run_a2000_c1/diff_images/akson-ocr-lite/all_pages` (10 หน้าที่ผิดเยอะสุด: `ocr_benchmark_outputs/run_a2000_c1/diff_images/akson-ocr-lite/worst_10`)

### `paddleocr-ppocrv5-thai` (PaddleOCR PP-OCRv5 Thai)
- **แกนที่ 1 (การอ่านข้อความ)**: CER `17.44%` | Char Acc `82.56%` | Word F1 `81.35%` | Thai WER `32.05%` | TrueDel `14,564` | Reloc `635` | Completeness `91.4%` (หน้าข้อความหายผิดปกติ: `16` หน้า)
- **แกนที่ 2 (โครงสร้างตาราง)**: TEDS `58.39%` | พบตาราง `37` หน้า | Table Parse Validity `100.0%`
- **ความเร็วและปริมาณงาน**: Latency p95 **`27075.4 ms`** (`27.08 s`) | Throughput `3.5 pages/min` (**`5,094 pages/day`**) | `82.8 chars/s`
- **วงจรโหลด/คืนพื้นที่**: Pull `0.0 s` | Load/Ready `0.0 s` | Disk `0.00 GB` | Purged `0.94 GB` (`True`)
- **ทรัพยากรเครื่อง**: CPU avg `12.2%` | RAM peak `5.6 GB` | Bottleneck: `Queue / Client Concurrency / Network Bound`
- **โฟลเดอร์รูปไฮไลต์**: `ocr_benchmark_outputs/run_a2000_c1/diff_images/paddleocr-ppocrv5-thai/all_pages` (10 หน้าที่ผิดเยอะสุด: `ocr_benchmark_outputs/run_a2000_c1/diff_images/paddleocr-ppocrv5-thai/worst_10`)

### `tesseract5-tha` (Tesseract 5 (tha+eng, tessdata_best))
- **แกนที่ 1 (การอ่านข้อความ)**: CER `29.89%` | Char Acc `70.11%` | Word F1 `73.19%` | Thai WER `49.75%` | TrueDel `19,920` | Reloc `1,994` | Completeness `96.0%` (หน้าข้อความหายผิดปกติ: `15` หน้า)
- **แกนที่ 2 (โครงสร้างตาราง)**: TEDS `0.00%` | พบตาราง `0` หน้า | Table Parse Validity `-`
- **ความเร็วและปริมาณงาน**: Latency p95 **`2856.6 ms`** (`2.86 s`) | Throughput `39.8 pages/min` (**`57,308 pages/day`**) | `924.9 chars/s`
- **วงจรโหลด/คืนพื้นที่**: Pull `6.9 s` | Load/Ready `0.0 s` | Disk `0.02 GB` | Purged `0.02 GB` (`True`)
- **ทรัพยากรเครื่อง**: CPU avg `5.9%` | RAM peak `2.6 GB` | Bottleneck: `Queue / Client Concurrency / Network Bound`
- **โฟลเดอร์รูปไฮไลต์**: `ocr_benchmark_outputs/run_a2000_c1/diff_images/tesseract5-tha/all_pages` (10 หน้าที่ผิดเยอะสุด: `ocr_benchmark_outputs/run_a2000_c1/diff_images/tesseract5-tha/worst_10`)

### `docling-easyocr` (Docling + EasyOCR (th+en GPU))
- **แกนที่ 1 (การอ่านข้อความ)**: CER `38.10%` | Char Acc `61.90%` | Word F1 `69.07%` | Thai WER `50.18%` | TrueDel `45,145` | Reloc `1,071` | Completeness `72.5%` (หน้าข้อความหายผิดปกติ: `78` หน้า)
- **แกนที่ 2 (โครงสร้างตาราง)**: TEDS `55.06%` | พบตาราง `37` หน้า | Table Parse Validity `100.0%`
- **ความเร็วและปริมาณงาน**: Latency p95 **`8832.2 ms`** (`8.83 s`) | Throughput `14.4 pages/min` (**`20,787 pages/day`**) | `263.5 chars/s`
- **วงจรโหลด/คืนพื้นที่**: Pull `13.6 s` | Load/Ready `0.0 s` | Disk `0.00 GB` | Purged `1.76 GB` (`True`)
- **ทรัพยากรเครื่อง**: CPU avg `3.5%` | RAM peak `9.7 GB` | Bottleneck: `Queue / Client Concurrency / Network Bound`
- **โฟลเดอร์รูปไฮไลต์**: `ocr_benchmark_outputs/run_a2000_c1/diff_images/docling-easyocr/all_pages` (10 หน้าที่ผิดเยอะสุด: `ocr_benchmark_outputs/run_a2000_c1/diff_images/docling-easyocr/worst_10`)

