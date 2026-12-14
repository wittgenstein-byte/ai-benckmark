"""Unit and integration tests for the 9-model Thai OCR Benchmark suite."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import fields, replace
from pathlib import Path
from unittest.mock import MagicMock, patch

from ocr_benchmark.config import OCRBenchmarkConfig, OCRModelSpec, load_ocr_config
from ocr_benchmark.dataset import (
    _extract_doc_id,
    extract_ground_truth,
    is_row_human_verified,
    prepare_benchmark_dataset,
    stratified_sample_records,
)
from ocr_benchmark.engines import (
    DoclingEasyOCREngine,
    join_reading_order_lines,
    sort_ocr_boxes_reading_order,
)
from ocr_benchmark.metrics import (
    ModelAggregateMetrics,
    aggregate_model_metrics,
    char_edit_distance_and_opcodes,
    evaluate_page,
)
from ocr_benchmark.normalize import normalize_thai_ocr_text
from ocr_benchmark.runner import re_evaluate_run, run_ocr_suite
from ocr_benchmark.table_parser import compute_teds_score, extract_tables_and_segments, flatten_document_for_eval
from ocr_benchmark.ui.server import BenchmarkUIController, create_stdlib_http_server
from ocr_benchmark.visualizer import build_diff_spans, populate_worst_k_images, render_page_diff_artifacts, sanitize_slug


def _urlopen_local(url_or_req, timeout: float = 5.0):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return opener.open(url_or_req, timeout=timeout)


class TestOCRConfig(unittest.TestCase):
    def test_load_9_models_in_exact_order(self) -> None:
        os.environ["VLLM_PORT"] = "8123"
        os.environ["VLLM_API_KEY"] = "test-secret"
        try:
            bench_cfg, models = load_ocr_config("configs/ocr_models.json")
            self.assertEqual(bench_cfg.dataset_id, "narawit16/thai-govern-test-ocr")
            self.assertTrue(bench_cfg.only_human_verified)
            self.assertEqual(bench_cfg.sample_size, 100)
            self.assertEqual(bench_cfg.checkpoint_every_n, 20)

            expected_order = [
                "tesseract5-tha",
                "akson-ocr-lite",
                "openthai-ocr-md-2.0",
                "openthai-ocr-md-2.1",
                "openthai-ocr-md-2.2",
                "typhoon-ocr-2",
                "qwen36-35b-a3b-vlm",
                "docling-easyocr",
                "paddleocr-ppocrv5-thai",
                "openthai2.0-qwen3.8-27b",
            ]
            self.assertEqual(list(models.keys()), expected_order)
            self.assertEqual(models["typhoon-ocr-2"].base_url, "http://127.0.0.1:8123/v1")
            self.assertEqual(models["typhoon-ocr-2"].api_key, "test-secret")
        finally:
            os.environ.pop("VLLM_PORT", None)
            os.environ.pop("VLLM_API_KEY", None)

    def test_yaml_fallback_loads_sibling_json_when_pyyaml_absent(self) -> None:
        bench_cfg, models = load_ocr_config("configs/ocr_models.yaml")
        self.assertEqual(len(models), 10)
        self.assertEqual(bench_cfg.sample_size, 100)


class TestQwenCompletionTelemetry(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def _event(payload):
        return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"

    async def test_stream_diagnostics_survive_run_and_reevaluation(self) -> None:
        import httpx
        from ocr_benchmark.config import apply_instance_tag
        from ocr_benchmark.engines import VLLMVisionEngine

        _, models = load_ocr_config("configs/ocr_models.yaml")
        spec = models["openthai2.0-qwen3.8-27b"]
        spec, = apply_instance_tag({spec.name: spec}, "dgx").values()
        raw_text = "  <think>internal</think>\nเนื้อหาที่อ่านได้  "
        success_usage = {"prompt_tokens": 120, "completion_tokens": 16, "total_tokens": 136,
                         "completion_tokens_details": {"reasoning_tokens": 2}}
        limit_usage = {"prompt_tokens": 120, "completion_tokens": spec.max_tokens,
                       "total_tokens": 120 + spec.max_tokens}

        def stream(content, reason=None, usage=None):
            body = self._event({"choices": [{"delta": {"content": content}}]})
            if reason is not None:
                body += self._event({"choices": [{"delta": {}, "finish_reason": reason}]})
                body += self._event({"choices": [], "usage": usage}) + "data: [DONE]\n\n"
            return httpx.Response(200, text=body)

        responses = iter([
            stream(raw_text, "stop", success_usage),
            stream("ต้นเอกสาร"),
            stream("ข้อความวนซ้ำ " * 3, "length", limit_usage),
            stream(raw_text, "stop", success_usage),
            stream("ต้นเอกสาร"),
            stream("ข้อความวนซ้ำ " * 3, "length", limit_usage),
        ])
        engine = VLLMVisionEngine()
        await engine.close()
        engine._client = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: next(responses)))
        self.addAsyncCleanup(engine.close)

        predict_page = engine.predict_page

        async def predict_with_fixed_latency(*args, **kwargs):
            result = await predict_page(*args, **kwargs)
            latency = {"stream_interrupted": 900.0, "max_tokens": 2000.0}.get(result.completion_issue, 42.0)
            return replace(result, latency_ms=latency)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = OCRBenchmarkConfig(
                sample_size=3, warmup_pages=0, checkpoint_every_n=1, save_diff_images=False,
                data_dir=str(root / "data"), output_dir=str(root / "out"),
            )
            with (
                patch("ocr_benchmark.runner.create_ocr_engine", return_value=engine),
                patch.object(engine, "predict_page", side_effect=predict_with_fixed_latency),
            ):
                result = await run_ocr_suite(
                    cfg, [spec], run_id="telemetry", backend_override="mock", use_docker=False,
                    speed_mode="both", throughput_pages=3,
                )
            self.assertEqual(result["failed_models"], {})
            run_dir = Path(result["run_dir"])
            predictions, = run_dir.glob("models/*/predictions.jsonl")
            records = [json.loads(line) for line in predictions.read_text().splitlines()]
            complete, interrupted, capped = records
            self.assertEqual(complete["prediction_raw"], raw_text)
            self.assertNotIn("<think>", complete["prediction"])
            self.assertEqual(complete["finish_reason"], "stop")
            self.assertEqual(complete["token_usage"], success_usage)
            self.assertIsNone(interrupted["finish_reason"])
            self.assertIsNone(interrupted["token_usage"])
            self.assertEqual(interrupted["prediction_raw"], "ต้นเอกสาร")
            self.assertEqual(interrupted["metrics"]["completion_issue"], "stream_interrupted")
            self.assertEqual(capped["finish_reason"], "length")
            self.assertEqual(capped["token_usage"], limit_usage)
            self.assertEqual(capped["metrics"]["completion_issue"], "max_tokens")

            metrics = result["results"][0]["metrics"]
            self.assertEqual(metrics["latency_p95_ms"], complete["metrics"]["latency_ms"])
            self.assertEqual(metrics["latency_sample_pages"], 1)
            self.assertEqual(metrics["stream_interrupted_pages"], 1)
            self.assertEqual(metrics["max_tokens_pages"], 1)
            self.assertEqual(metrics["throughput_latency_p95_ms"], 42.0)
            rescored = re_evaluate_run(cfg, run_id="telemetry", save_diffs=False)
            self.assertEqual(rescored["results"][0]["metrics"]["latency_p95_ms"], metrics["latency_p95_ms"])
            saved = [json.loads(line) for line in predictions.read_text().splitlines()]
            for before, after in zip(records, saved):
                self.assertEqual(after["token_usage"], before["token_usage"])
                self.assertEqual(after["prediction_raw"], before["prediction_raw"])
                self.assertEqual(after["metrics"]["completion_issue"], before["metrics"]["completion_issue"])

    async def test_transport_error_preserves_partial_raw_output(self) -> None:
        import httpx
        from ocr_benchmark.engines import VLLMVisionEngine

        raw_frame = self._event({"choices": [{"delta": {"content": "ตอนต้น"}}]}).encode()

        class BrokenStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield raw_frame
                raise httpx.ReadError("simulated socket failure")

        _, models = load_ocr_config("configs/ocr_models.yaml")
        spec = models["openthai2.0-qwen3.8-27b"]
        engine = VLLMVisionEngine()
        await engine.close()
        engine._client = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda request: httpx.Response(200, stream=BrokenStream())
        ))
        self.addAsyncCleanup(engine.close)
        with patch("ocr_benchmark.engines._image_to_data_url", return_value="data:image/png;base64,"):
            result = await engine.predict_page(Path("mock.png"), spec, timeout_s=1)
        self.assertFalse(result.success)
        self.assertEqual(result.raw_text, "ตอนต้น")
        self.assertEqual(result.completion_issue, "stream_interrupted")
        self.assertIn("ReadError", result.error)

    async def test_non_streaming_response_records_token_limit(self) -> None:
        from io import BytesIO
        from ocr_benchmark.engines import VLLMVisionEngine

        _, models = load_ocr_config("configs/ocr_models.yaml")
        spec = models["openthai2.0-qwen3.8-27b"]
        usage = {"prompt_tokens": 123, "completion_tokens": spec.max_tokens,
                 "total_tokens": 123 + spec.max_tokens}
        reply = {"choices": [{"message": {"content": "ผลบางส่วน"}, "finish_reason": "length"}], "usage": usage}
        engine = VLLMVisionEngine()
        await engine.close()
        engine._client = None
        with (
            patch("ocr_benchmark.engines._image_to_data_url", return_value="data:image/png;base64,"),
            patch("ocr_benchmark.engines.urllib.request.urlopen", return_value=BytesIO(json.dumps(reply).encode())),
        ):
            result = await engine.predict_page(Path("mock.png"), spec, timeout_s=1)
        self.assertEqual(result.finish_reason, "length")
        self.assertEqual(result.raw_text, "ผลบางส่วน")
        self.assertEqual(result.token_usage, usage)
        self.assertEqual(result.completion_issue, "max_tokens")

    def test_latency_is_unavailable_when_all_pages_are_excluded(self) -> None:
        pages = [
            evaluate_page("cut", "forms", "target", "fragment", 900, success=False,
                          completion_issue="stream_interrupted")[0],
            evaluate_page("limit", "forms", "target", "extra", 2000, completion_issue="max_tokens")[0],
        ]
        for group in (pages, pages[:1], pages[1:]):
            agg = aggregate_model_metrics(group, total_inference_s=3.0)
            self.assertIsNone(agg.latency_p95_ms)
            self.assertIsNone(agg.latency_p95_s)
            self.assertEqual(agg.latency_sample_pages, 0)
            self.assertEqual(agg.evaluated_pages, len(group))

        from llm_benchmark.monitor import diagnose_bottleneck, summarize_system_samples
        from ocr_benchmark.report import build_model_result_payload, save_leaderboard_and_report

        _, models = load_ocr_config("configs/ocr_models.yaml")
        spec = models["openthai2.0-qwen3.8-27b"]
        sys_summary = summarize_system_samples([])
        agg = aggregate_model_metrics(pages, total_inference_s=3.0)
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            result = build_model_result_payload(
                spec, agg, sys_summary, diagnose_bottleneck(sys_summary), {}, run_dir, run_dir,
            )
            written = save_leaderboard_and_report(run_dir, "excluded", OCRBenchmarkConfig(), {}, [result])
            report = written["report_md"].read_text(encoding="utf-8")
            self.assertIn("Latency p95 N/A", report)
            self.assertIn("Excluded: 1 interrupted streams, 1 token-limit responses", report)


class TestThaiNormalizationAndMetrics(unittest.TestCase):
    def test_normalize_thai_and_markup(self) -> None:
        raw = (
            "<think>reasoning hidden</think>\n"
            "```markdown\n"
            "# ประกาศกระทรวง\n"
            "<table><tr><td>คำ\u200bสั่ง</td><td>ส\u0e4d\u0e32นักงาน</td></tr></table>\n"
            "```"
        )
        cleaned = normalize_thai_ocr_text(raw, strip_markup=True)
        self.assertEqual(cleaned, "ประกาศกระทรวง คำสั่ง สำนักงาน")
        self.assertNotIn("reasoning", cleaned)
        self.assertNotIn("\u200b", cleaned)
        self.assertIn("สำนักงาน", cleaned)

    def test_metrics_p95_only_and_opcodes(self) -> None:
        field_names = {f.name for f in fields(ModelAggregateMetrics)}
        self.assertIn("latency_p95_ms", field_names)
        self.assertIn("latency_p95_s", field_names)
        self.assertNotIn("latency_p50_ms", field_names)
        self.assertNotIn("latency_p90_ms", field_names)
        self.assertNotIn("latency_p99_ms", field_names)
        self.assertNotIn("latency_mean_ms", field_names)

        gt = "หนังสือราชการ เลขที่ 123/2569"
        pred = "หนังสือราชการ เลขที 123/2568"
        edits, dels, ins, subs, opcodes = char_edit_distance_and_opcodes(gt, pred)
        self.assertEqual(edits, 2)
        self.assertEqual(dels, 1)
        self.assertEqual(subs, 1)
        self.assertEqual(ins, 0)
        self.assertTrue(any(op[0] == "delete" for op in opcodes))

        p1, _, _, _ = evaluate_page("d1", "cfg", gt, pred, latency_ms=100.0)
        p2, _, _, _ = evaluate_page("d2", "cfg", gt, gt, latency_ms=200.0)
        agg = aggregate_model_metrics([p1, p2], total_inference_s=0.3)
        self.assertAlmostEqual(agg.latency_p95_ms, 195.0, places=1)
        self.assertGreater(agg.pages_per_day, 0.0)

    def test_reading_order_box_sorting(self) -> None:
        boxes = [
            {"text": "บรรทัด2-ขวา", "polygon": [[300, 60], [450, 60], [450, 82], [300, 82]], "score": 0.9},
            {"text": "บรรทัด1-ขวา", "polygon": [[310, 12], [460, 12], [460, 34], [310, 34]], "score": 0.9},
            {"text": "บรรทัด2-ซ้าย", "polygon": [[40, 62], [180, 62], [180, 84], [40, 84]], "score": 0.9},
            {"text": "บรรทัด1-ซ้าย", "polygon": [[40, 10], [180, 10], [180, 32], [40, 32]], "score": 0.9},
        ]
        sorted_boxes = sort_ocr_boxes_reading_order(boxes)
        self.assertEqual(
            [b["text"] for b in sorted_boxes],
            ["บรรทัด1-ซ้าย", "บรรทัด1-ขวา", "บรรทัด2-ซ้าย", "บรรทัด2-ขวา"],
        )
        joined = join_reading_order_lines(boxes)
        self.assertEqual(joined, "บรรทัด1-ซ้าย บรรทัด1-ขวา\nบรรทัด2-ซ้าย บรรทัด2-ขวา")


class TestStratifiedDatasetSampling(unittest.TestCase):
    def test_human_verified_filter_and_771_to_100_stratified(self) -> None:
        self.assertTrue(is_row_human_verified({"human_verified": True}, "cfg"))
        self.assertFalse(is_row_human_verified({"human_verified": False}, "cfg"))
        self.assertTrue(is_row_human_verified({}, "human_verified_forms"))
        self.assertEqual(
            extract_ground_truth({"ground_truth_text": "ประกาศสำนักนายกฯ", "gt_status": "human_verified"}),
            "ประกาศสำนักนายกฯ",
        )
        self.assertTrue(is_row_human_verified({"gt_status": "human_verified", "source": "sll"}, "dla_bulk", "train"))
        self.assertFalse(is_row_human_verified({"gt_status": "pseudo_label", "source": "sll"}, "dla_bulk", "train"))
        self.assertEqual(
            _extract_doc_id({"doc_id": "doc01", "page_num": 3}, "lawgoth", "train", 0),
            "lawgoth__doc01_p003",
        )

        counts = {"forms": 300, "circulars": 220, "gazettes": 151, "minutes": 100}
        self.assertEqual(sum(counts.values()), 771)

        records_by_cfg = {
            cfg: [{"doc_id": f"{cfg}_{i:04d}", "config_name": cfg, "gt": "x"} for i in range(n)]
            for cfg, n in counts.items()
        }
        sample_a = stratified_sample_records(records_by_cfg, sample_size=100, seed=42)
        sample_b = stratified_sample_records(records_by_cfg, sample_size=100, seed=42)
        self.assertEqual(len(sample_a), 100)
        self.assertEqual([r["doc_id"] for r in sample_a], [r["doc_id"] for r in sample_b])
        for cfg in counts:
            self.assertGreater(sum(1 for r in sample_a if r["config_name"] == cfg), 0)


class TestDiffImagesCheckpointResumePurgeAndUI(unittest.TestCase):
    def test_diff_png_creation_worst_10_resume_purge_and_ui(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "data"
            out_dir = tmp_path / "out"

            bench_cfg = OCRBenchmarkConfig(
                sample_size=6,
                warmup_pages=1,
                checkpoint_every_n=2,
                data_dir=str(data_dir),
                output_dir=str(out_dir),
                save_diff_images=True,
                worst_k_images=3,
                auto_git_commit=False,
                purge_weights_after_model=True,
            )
            models = [
                OCRModelSpec(name="tesseract5-tha", display_name="Tesseract 5", engine_type="mock", concurrency=2),
                OCRModelSpec(name="typhoon-ocr-2", display_name="Typhoon OCR 2", engine_type="mock", concurrency=2),
            ]

            # 1. Verify synthetic dataset + standalone diff PNG rendering & worst_10 mkdir
            samples, _ = prepare_benchmark_dataset(bench_cfg, synthetic_fallback=True, limit=6)
            self.assertEqual(len(samples), 6)

            run_dir = out_dir / "run_resume_test"
            pm, gt_n, pred_n, ops = evaluate_page("doc_x", "forms", "ทดสอบข้อความราชการ", "ทดสอบข้อความ", latency_ms=55.0)
            art = render_page_diff_artifacts(
                run_dir=run_dir,
                model_name="tesseract5-tha",
                sample_index=0,
                source_image_path=Path(samples[0].image_path),
                page_metrics=pm,
                gt_raw="ทดสอบข้อความราชการ",
                pred_raw="ทดสอบข้อความ",
                gt_norm=gt_n,
                pred_norm=pred_n,
                opcodes=ops,
                model_p95_ms=55.0,
            )
            self.assertTrue(art["all_pages_dir"].is_dir())
            self.assertTrue(art["worst_dir"].is_dir())
            self.assertTrue(art["png_path"].read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertTrue(art["html_path"].exists())

            copied = populate_worst_k_images(
                run_dir,
                "tesseract5-tha",
                [{"diff_image_path": str(art["png_path"]), "metrics": {"cer": pm.cer, "char_edits": pm.char_edits}}],
                k=3,
            )
            self.assertEqual(len(copied), 1)
            self.assertTrue(copied[0].exists())

            # 2. Simulate pause early during run_ocr_suite, then resume same run_id
            pause_ev = threading.Event()
            seen_pages: list[int] = []

            def _progress_pause(ev: dict) -> None:
                if ev.get("stage") == "running" and ev.get("completed_pages", 0) >= 3:
                    seen_pages.append(int(ev["completed_pages"]))
                    pause_ev.set()

            asyncio.run(
                run_ocr_suite(
                    bench_config=bench_cfg,
                    models=models,
                    run_id="run_paused_check",
                    backend_override="mock",
                    use_docker=False,
                    limit=6,
                    pause_event=pause_ev,
                    on_progress=_progress_pause,
                )
            )
            self.assertTrue(seen_pages)

            # Resume same run_id to completion
            resumed = asyncio.run(
                run_ocr_suite(
                    bench_config=bench_cfg,
                    models=models,
                    run_id="run_paused_check",
                    backend_override="mock",
                    use_docker=False,
                    limit=6,
                )
            )
            self.assertEqual(resumed["models_completed"], 2)

            run_checked_dir = out_dir / "run_paused_check"
            self.assertTrue((run_checked_dir / "leaderboard.json").exists())
            self.assertTrue((run_checked_dir / "benchmark_report.md").exists())
            self.assertTrue((run_checked_dir / "commits_index.json").exists())

            lb = json.loads((run_checked_dir / "leaderboard.json").read_text(encoding="utf-8"))
            self.assertEqual(lb["latency_metric"], "p95_only")
            self.assertEqual(len(lb["models"]), 2)
            for m_res in lb["models"]:
                self.assertTrue(m_res["metrics"]["weights_purged"])
                self.assertGreater(m_res["metrics"]["purged_freed_gb"], 0.0)
                m_slug = m_res["model"]["name"]
                self.assertFalse((data_dir / "ephemeral_cache" / m_slug).exists())
                self.assertEqual(len(list((run_checked_dir / "diff_images" / m_slug / "all_pages").glob("*.png"))), 6)
                self.assertEqual(len(list((run_checked_dir / "diff_images" / m_slug / "worst_10").glob("*.png"))), 3)

            # 3. Verify Web UI HTTP endpoints
            controller = BenchmarkUIController(
                bench_config=bench_cfg,
                models={m.name: m for m in models},
                default_backend="mock",
                use_docker=False,
                initial_run_id="run_paused_check",
            )
            server = create_stdlib_http_server(controller, host="127.0.0.1", port=0)
            srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
            srv_thread.start()
            try:
                port = server.server_address[1]
                base = f"http://127.0.0.1:{port}"
                html_home = _urlopen_local(f"{base}/").read().decode("utf-8")
                self.assertIn("Thai Government OCR Benchmark", html_home)

                status_data = json.loads(_urlopen_local(f"{base}/api/status").read().decode("utf-8"))
                self.assertEqual(status_data["active_run_id"], "run_paused_check")

                lb_api = json.loads(_urlopen_local(f"{base}/api/leaderboard").read().decode("utf-8"))
                self.assertEqual(len(lb_api["models"]), 2)

                commits_api = json.loads(_urlopen_local(f"{base}/api/commits").read().decode("utf-8"))
                self.assertEqual(len(commits_api["commits"]), 2)

                pages_api = json.loads(
                    _urlopen_local(f"{base}/api/pages?model=tesseract5-tha&filter=worst_10").read().decode("utf-8")
                )
                self.assertEqual(len(pages_api["pages"]), 6)
                first_doc = pages_api["pages"][0]["doc_id"]

                diff_api = json.loads(
                    _urlopen_local(f"{base}/api/pages/{first_doc}/diff?model=tesseract5-tha").read().decode("utf-8")
                )
                self.assertIn("spans", diff_api)
                self.assertIn("annotated_image_url", diff_api)
                media_url = diff_api["diff_image_url"]
                self.assertTrue(media_url.startswith("/api/media/"))
                png_bytes = _urlopen_local(f"{base}{media_url}").read()
                self.assertTrue(png_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
                ann_url = diff_api["annotated_image_url"]
                self.assertTrue(ann_url.startswith("/api/media/"))
                ann_bytes = _urlopen_local(f"{base}{ann_url}").read()
                self.assertTrue(ann_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
            finally:
                server.shutdown()
                server.server_close()


class TestSecurityHardening(unittest.TestCase):
    def test_dockerignore_excludes_secrets_and_data(self) -> None:
        dockerignore = Path(".dockerignore")
        self.assertTrue(dockerignore.exists())
        lines = {line.strip() for line in dockerignore.read_text(encoding="utf-8").splitlines() if line.strip()}
        for required in (".env", ".git", "ocr_benchmark_data/", "ocr_benchmark_outputs/"):
            self.assertIn(required, lines)

    def test_env_var_default_expansion_and_localhost_binding(self) -> None:
        os.environ.pop("VLLM_PORT", None)
        _, models_default = load_ocr_config("configs/ocr_models.json")
        self.assertEqual(models_default["typhoon-ocr-2"].base_url, "http://127.0.0.1:8000/v1")

        os.environ["VLLM_PORT"] = "8999"
        try:
            _, models_custom = load_ocr_config("configs/ocr_models.json")
            self.assertEqual(models_custom["typhoon-ocr-2"].base_url, "http://127.0.0.1:8999/v1")
        finally:
            os.environ.pop("VLLM_PORT", None)

    def test_orchestrator_enforces_loopback_and_non_empty_api_key(self) -> None:
        from ocr_benchmark.lifecycle import DockerModelOrchestrator

        spec = OCRModelSpec(
            name="typhoon-ocr-2",
            display_name="Typhoon",
            engine_type="vllm_vision",
            hf_repo_id="typhoon-ai/typhoon-ocr2-2b",
            base_url="http://127.0.0.1:8000/v1",
            api_key="EMPTY",
        )
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            orch = DockerModelOrchestrator(vllm_image="ocr-vllm-spark:latest")
            recorded_cmds: list[list[str]] = []

            class _FakeResp:
                status = 200
                def __enter__(self): return self
                def __exit__(self, *a): return False

            def _fake_run(cmd, **kwargs):
                recorded_cmds.append(cmd)
                return type("P", (), {"returncode": 0, "stdout": "", "stderr": ""})()

            os.environ.pop("OCR_DOCKER_NETWORK", None)
            os.environ.pop("VLLM_API_KEY", None)
            with patch("ocr_benchmark.lifecycle.subprocess.run", side_effect=_fake_run), \
                 patch("ocr_benchmark.lifecycle.urllib.request.urlopen", return_value=_FakeResp()):
                orch.start_vllm_for_model(spec, cache_dir, ready_timeout_s=5.0)

            docker_run_cmd = [c for c in recorded_cmds if len(c) > 2 and c[0] == "docker" and c[1] == "run"][0]
            self.assertEqual(orch.vllm_image, "ocr-vllm-spark:latest")
            self.assertIn("127.0.0.1:8000:8000", docker_run_cmd)
            self.assertIn("TRITON_CACHE_DIR=/tmp/triton", docker_run_cmd)
            self.assertIn("USER=ocr", docker_run_cmd)
            self.assertNotEqual(spec.api_key, "EMPTY")
            self.assertGreaterEqual(len(spec.api_key), 32)
            self.assertIn(f"VLLM_API_KEY={spec.api_key}", docker_run_cmd)

    def test_orchestrator_retries_triton_attn_when_flashinfer_crashes(self) -> None:
        from ocr_benchmark.lifecycle import DockerModelOrchestrator

        spec = OCRModelSpec(
            name="openthai-ocr-md-2.0",
            display_name="OpenThai MD 2.0",
            engine_type="openthai_md",
            hf_repo_id="iapp/OpenThai2.2-OCR-Markdown-20261127",
            revision="v2.0.0",
            base_url="http://127.0.0.1:8000/v1",
            api_key="test-secret-key",
            vllm_serve_args=["--served-model-name", "openthai-ocr-md-2.0", "--dtype", "bfloat16"],
        )
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            orch = DockerModelOrchestrator(vllm_image="ocr-vllm-spark:latest")
            run_cmds: list[list[str]] = []
            url_calls = 0

            class _FakeResp:
                status = 200
                def __enter__(self): return self
                def __exit__(self, *a): return False

            def _fake_run(cmd, **kwargs):
                if len(cmd) > 2 and cmd[0] == "docker" and cmd[1] == "run":
                    run_cmds.append(cmd)
                return type("P", (), {"returncode": 0, "stdout": "", "stderr": ""})()

            def _fake_urlopen(req, timeout=3.0):
                nonlocal url_calls
                url_calls += 1
                if len(run_cmds) == 1:
                    raise OSError("connection refused")
                return _FakeResp()

            clean_env = {k: v for k, v in os.environ.items() if k not in {"OCR_DOCKER_NETWORK", "VLLM_ATTENTION_BACKEND"}}
            with (
                patch.dict(os.environ, clean_env, clear=True),
                patch("ocr_benchmark.lifecycle.subprocess.run", side_effect=_fake_run),
                patch("ocr_benchmark.lifecycle.urllib.request.urlopen", side_effect=_fake_urlopen),
                patch.object(orch, "is_container_running", side_effect=[False, True]),
                patch.object(
                    orch,
                    "get_container_logs",
                    return_value='File "/usr/local/lib/python3.12/dist-packages/vllm/v1/attention/backends/flashinfer.py", line 12, in <module>\nPermissionError: /usr/local/lib/python3.12/dist-packages/flashinfer_cubin',
                ),
            ):
                orch.start_vllm_for_model(spec, cache_dir, ready_timeout_s=5.0)

            self.assertEqual(len(run_cmds), 2)
            second_cmd = run_cmds[1]
            self.assertIn("FLASHINFER_WORKSPACE_BASE=/tmp/flashinfer", second_cmd)
            self.assertIn("VLLM_USE_FLASHINFER_SAMPLER=0", second_cmd)
            self.assertIn("VLLM_GDN_PREFILL_BACKEND=triton", second_cmd)
            self.assertIn("PYTHONPATH=/models/pyshim", second_cmd)
            self.assertIn("VLLM_ATTENTION_BACKEND=TRITON_ATTN", second_cmd)
            self.assertIn("--attention-backend TRITON_ATTN", second_cmd[-1])
            self.assertEqual(orch._fallback_attention_backend, "TRITON_ATTN")
            self.assertTrue((cache_dir / "pyshim" / "sitecustomize.py").exists())

            # Verify sitecustomize.py masks ABI-broken flash_attn AND wraps vllm resolve_obj_by_qualname
            fake_site = Path(tmp) / "fake_site"
            (fake_site / "flash_attn").mkdir(parents=True, exist_ok=True)
            (fake_site / "flash_attn" / "__init__.py").write_text("raise RuntimeError('should be masked')\n", encoding="utf-8")
            (fake_site / "flash_attn" / "flash_attn_2_cuda.so").write_bytes(b"NOT_A_VALID_SHARED_LIB")
            dist_info = fake_site / "flash_attn-2.7.0.dist-info"
            dist_info.mkdir(parents=True, exist_ok=True)
            (dist_info / "METADATA").write_text("Metadata-Version: 2.1\nName: flash-attn\nVersion: 2.7.0\n", encoding="utf-8")

            # Simulated vllm.utils.import_utils + vllm.v1.attention.backends.flashinfer + topk_topp_sampler
            (fake_site / "vllm" / "utils").mkdir(parents=True, exist_ok=True)
            (fake_site / "vllm" / "__init__.py").write_text("", encoding="utf-8")
            (fake_site / "vllm" / "utils" / "__init__.py").write_text("", encoding="utf-8")
            (fake_site / "vllm" / "utils" / "import_utils.py").write_text(
                "import importlib\n"
                "def resolve_obj_by_qualname(qualname: str):\n"
                "    mod_name, attr_name = qualname.rsplit('.', 1)\n"
                "    return getattr(importlib.import_module(mod_name), attr_name)\n",
                encoding="utf-8",
            )
            (fake_site / "vllm" / "v1" / "attention" / "backends").mkdir(parents=True, exist_ok=True)
            (fake_site / "vllm" / "v1" / "sample" / "ops").mkdir(parents=True, exist_ok=True)
            (fake_site / "vllm" / "model_executor" / "layers" / "mamba" / "gdn").mkdir(parents=True, exist_ok=True)
            for pkg_init in (
                fake_site / "vllm" / "v1" / "__init__.py",
                fake_site / "vllm" / "v1" / "attention" / "__init__.py",
                fake_site / "vllm" / "v1" / "attention" / "backends" / "__init__.py",
                fake_site / "vllm" / "v1" / "sample" / "__init__.py",
                fake_site / "vllm" / "v1" / "sample" / "ops" / "__init__.py",
                fake_site / "vllm" / "model_executor" / "__init__.py",
                fake_site / "vllm" / "model_executor" / "layers" / "__init__.py",
                fake_site / "vllm" / "model_executor" / "layers" / "mamba" / "__init__.py",
                fake_site / "vllm" / "model_executor" / "layers" / "mamba" / "gdn" / "__init__.py",
            ):
                pkg_init.write_text("", encoding="utf-8")
            (fake_site / "vllm" / "v1" / "attention" / "backends" / "flashinfer.py").write_text(
                "from flashinfer import BatchDecodeWithPagedKVCacheWrapper\n"
                "class FlashInferBackend: pass\n",
                encoding="utf-8",
            )
            (fake_site / "vllm" / "v1" / "sample" / "ops" / "topk_topp_sampler.py").write_text(
                "def flashinfer_sampler_supported() -> bool:\n"
                "    from vllm.v1.attention.backends.flashinfer import FlashInferBackend\n"
                "    return FlashInferBackend is not None\n",
                encoding="utf-8",
            )
            (fake_site / "vllm" / "model_executor" / "layers" / "mamba" / "gdn" / "qwen_gdn_linear_attn.py").write_text(
                "def _resolve_gdn_prefill_backend(vllm_config):\n"
                "    return 'flashinfer', 'flashinfer'\n",
                encoding="utf-8",
            )

            probe_env = dict(os.environ)
            probe_env["PYTHONPATH"] = f"{cache_dir / 'pyshim'}{os.pathsep}{fake_site}"
            probe_code = (
                "import importlib.metadata as md, importlib.util as iu, json; "
                "from vllm.utils.import_utils import resolve_obj_by_qualname; "
                "from vllm.v1.sample.ops.topk_topp_sampler import flashinfer_sampler_supported; "
                "from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import _resolve_gdn_prefill_backend; "
                "assert iu.find_spec('flash_attn') is None; "
                "assert iu.find_spec('json') is not None; "
                "pkg_missing = False\n"
                "try:\n    md.version('flash-attn')\n"
                "except md.PackageNotFoundError:\n    pkg_missing = True\n"
                "assert pkg_missing; "
                "imp_missing = False\n"
                "try:\n    import flash_attn\n"
                "except ModuleNotFoundError:\n    imp_missing = True\n"
                "assert imp_missing; "
                "cls = resolve_obj_by_qualname('vllm.v1.attention.backends.flashinfer.FlashInferBackend'); "
                "assert cls.supports_compute_capability((12, 1)) is False; "
                "assert bool(cls.validate_configuration()); "
                "assert flashinfer_sampler_supported() is False; "
                "assert _resolve_gdn_prefill_backend(None) == ('flashinfer', 'triton'); "
                "print('SHIM_OK')"
            )
            shim_proc = __import__("subprocess").run(
                [sys.executable, "-c", probe_code],
                env=probe_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(shim_proc.returncode, 0, msg=shim_proc.stderr + "\n" + shim_proc.stdout)
            self.assertIn("SHIM_OK", shim_proc.stdout)

    def test_no_nonexistent_ngc_latest_tag_defaults(self) -> None:
        for rel_path in (
            "docker/ocr/Dockerfile.vllm.spark",
            "docker/ocr/Dockerfile.pipelines.spark",
            "ocr_benchmark/lifecycle.py",
        ):
            content = Path(rel_path).read_text(encoding="utf-8")
            self.assertNotIn("nvcr.io/nvidia/vllm:latest", content, f"Stale :latest NGC tag in {rel_path}")

        setup_text = Path("scripts/ocr/setup_dgx_spark.sh").read_text(encoding="utf-8")
        self.assertIn("resolve_arm64_image", setup_text)
        self.assertIn("nvcr.io/nvidia/vllm:26.01-py3", setup_text)

        pipe_dockerfile = Path("docker/ocr/Dockerfile.pipelines.spark").read_text(encoding="utf-8")
        self.assertNotIn('--constraint ""', pipe_dockerfile)
        self.assertIn("PIP_CONSTRAINT=/dev/null", pipe_dockerfile)
        self.assertIn("/opt/ocr-venv", pipe_dockerfile)

    def test_ui_token_auth_enforced_when_configured(self) -> None:
        import ocr_benchmark.ui.server as server_mod

        self.assertTrue(hasattr(server_mod, "Request"))
        self.assertTrue(hasattr(server_mod, "HTMLResponse"))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = OCRBenchmarkConfig(data_dir=str(tmp_path / "data"), output_dir=str(tmp_path / "out"))
            m = OCRModelSpec(name="tesseract5-tha", display_name="Tesseract", engine_type="mock")
            ctrl = BenchmarkUIController(cfg, {m.name: m}, ui_token="secret-test-token")
            server = create_stdlib_http_server(ctrl, host="127.0.0.1", port=0)
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{server.server_address[1]}"
                auth_chk = json.loads(_urlopen_local(f"{base}/api/auth-check").read().decode("utf-8"))
                self.assertTrue(auth_chk["auth_required"])

                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    _urlopen_local(f"{base}/api/status")
                self.assertEqual(ctx.exception.code, 401)

                req = urllib.request.Request(f"{base}/api/status", headers={"X-UI-Token": "secret-test-token"})
                ok_data = json.loads(_urlopen_local(req).read().decode("utf-8"))
                self.assertIn("models", ok_data)
                with (
                    patch("ocr_benchmark.preflight._probe_vllm_docker_cuda", return_value={"ok": True, "detail": "CUDA OK"}),
                    patch("ocr_benchmark.preflight._probe_hf_repo", return_value=(True, "HTTP 200")),
                ):
                    pf_req = urllib.request.Request(f"{base}/api/preflight", headers={"X-UI-Token": "secret-test-token"})
                    pf_data = json.loads(_urlopen_local(pf_req).read().decode("utf-8"))
                    self.assertIn("models", pf_data)
                    self.assertIn("vllm_docker", pf_data)
            finally:
                server.shutdown()
                server.server_close()

    def test_nemotron_cleanup_memory_clamp_and_fault_isolation(self) -> None:
        from ocr_benchmark.engines import _clean_nemotron_markdown
        from ocr_benchmark.lifecycle import _clamp_vllm_args_to_available_memory

        cleaned = _clean_nemotron_markdown("<x_0.1><y_0.2>ข้อความบรรทัด1<x_0.8><y_0.3><class_Text>บรรทัด2")
        self.assertEqual(cleaned, "ข้อความบรรทัด1\nบรรทัด2")

        clamped = _clamp_vllm_args_to_available_memory(
            ["--dtype", "bfloat16", "--gpu-memory-utilization", "0.85"],
            avail_ratio=0.50,
        )
        self.assertEqual(clamped[clamped.index("--gpu-memory-utilization") + 1], "0.45")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bench_cfg = OCRBenchmarkConfig(
                sample_size=3,
                warmup_pages=0,
                checkpoint_every_n=2,
                data_dir=str(tmp_path / "data"),
                output_dir=str(tmp_path / "out"),
                save_diff_images=False,
                purge_weights_after_model=True,
            )
            bad_model = OCRModelSpec(name="broken-model", display_name="Broken", engine_type="unknown_engine", concurrency=1)
            good_model = OCRModelSpec(name="tesseract5-tha", display_name="Tesseract", engine_type="mock", concurrency=1)

            with patch("ocr_benchmark.runner.prepare_benchmark_dataset") as mock_prep:
                from ocr_benchmark.dataset import generate_synthetic_thai_samples

                mock_prep.return_value = generate_synthetic_thai_samples(tmp_path / "data" / "dataset_3", sample_size=3, seed=42)
                summary = asyncio.run(
                    run_ocr_suite(
                        bench_config=bench_cfg,
                        models=[bad_model, good_model],
                        run_id="run_fault_iso",
                        backend_override=None,
                        use_docker=False,
                        limit=3,
                    )
                )
            self.assertIn("broken-model", summary["failed_models"])
            self.assertEqual(summary["models_completed"], 1)
            self.assertEqual(summary["results"][0]["model"]["name"], "tesseract5-tha")

    def test_preflight_checks_exact_bf16_memory_and_cuda(self) -> None:
        from ocr_benchmark.lifecycle import pull_model_weights
        from ocr_benchmark.preflight import run_preflight_checks

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bench_cfg = OCRBenchmarkConfig(
                data_dir=str(tmp_path / "data"),
                output_dir=str(tmp_path / "out"),
            )
            spec = OCRModelSpec(
                name="qwen36-35b-a3b-vlm",
                display_name="Qwen3.6 BF16",
                engine_type="vllm_vision",
                hf_repo_id="Qwen/Qwen3.6-35B-A3B",
                container_group="vllm-spark",
                vllm_serve_args=["--served-model-name", "qwen36", "--dtype", "bfloat16"],
                engine_options={"min_free_mem_gb_for_bf16": 76},
            )

            with (
                patch("ocr_benchmark.preflight._read_linux_available_memory_gb", return_value=62.0),
                patch("ocr_benchmark.preflight._probe_vllm_docker_cuda", return_value={"ok": True, "detail": "vLLM 0.9 CUDA OK (gpus=1)"}),
                patch("ocr_benchmark.preflight._probe_hf_repo", return_value=(True, "HTTP 200")) as mock_hf,
            ):
                low_mem_report = run_preflight_checks(bench_cfg, [spec], use_docker=True)
                self.assertFalse(low_mem_report["ok"])
                self.assertFalse(low_mem_report["models"][0]["mem_ok"])
                self.assertEqual(low_mem_report["models"][0]["hf_repo_id"], "Qwen/Qwen3.6-35B-A3B")
                mock_hf.assert_called_once_with("Qwen/Qwen3.6-35B-A3B", hf_token=None)

            with (
                patch("ocr_benchmark.preflight._read_linux_available_memory_gb", return_value=90.0),
                patch("ocr_benchmark.preflight._probe_vllm_docker_cuda", return_value={"ok": True, "detail": "vLLM 0.9 CUDA OK (gpus=1)"}),
                patch("ocr_benchmark.preflight._probe_hf_repo", return_value=(True, "HTTP 200")),
            ):
                ok_report = run_preflight_checks(bench_cfg, [spec], use_docker=True)
                self.assertTrue(ok_report["ok"])
                self.assertTrue(ok_report["models"][0]["mem_ok"])

            downloaded_repos: list[str] = []

            def _fake_snapshot(repo_id: str, revision: str, local_dir: str, token: str | None = None) -> str:
                downloaded_repos.append(repo_id)
                Path(local_dir).mkdir(parents=True, exist_ok=True)
                return local_dir

            fake_hf_hub = MagicMock()
            fake_hf_hub.snapshot_download = _fake_snapshot
            with (
                patch.dict(sys.modules, {"huggingface_hub": fake_hf_hub}),
                patch("ocr_benchmark.lifecycle._read_linux_available_memory_gb", return_value=62.0),
            ):
                pull_model_weights(spec, tmp_path / "data")
                self.assertEqual(downloaded_repos, ["Qwen/Qwen3.6-35B-A3B"])
                self.assertEqual(spec.hf_repo_id, "Qwen/Qwen3.6-35B-A3B")
                self.assertEqual(spec.vllm_serve_args[spec.vllm_serve_args.index("--dtype") + 1], "bfloat16")

    def test_preflight_rejects_outdated_vllm_for_openthai_md_and_qwen38(self) -> None:
        from ocr_benchmark.preflight import _parse_version_tuple, run_preflight_checks

        self.assertEqual(_parse_version_tuple("0.19.2rc1.dev134+gfe9c3d6c5.cu130"), (0, 19, 2))
        self.assertEqual(_parse_version_tuple("v0.32.0"), (0, 32, 0))
        self.assertIsNone(_parse_version_tuple("unknown"))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bench_cfg = OCRBenchmarkConfig(
                data_dir=str(tmp_path / "data"),
                output_dir=str(tmp_path / "out"),
            )
            openthai_md = OCRModelSpec(
                name="openthai-ocr-md-2.0",
                display_name="OpenThai OCR MD 2.0",
                engine_type="openthai_md",
                hf_repo_id="iapp/OpenThai2.0-OCR-Markdown",
                container_group="vllm-spark",
            )
            qwen38 = OCRModelSpec(
                name="openthai2.0-qwen3.8-27b",
                display_name="OpenThai 2.0 Qwen3.8-27B (BF16)",
                engine_type="vllm_vision",
                hf_repo_id="iapp/openthai2.0-qwen3.8-27b",
                container_group="vllm-spark",
                engine_options={"min_free_mem_gb_for_bf16": 60},
            )

            outdated_probe = {
                "ok": True,
                "cuda_available": True,
                "device_count": 1,
                "vllm_version": "0.19.2rc1.dev134+gfe9c3d6c5.cu130",
                "transformers_version": "5.6.0",
                "huggingface_hub_version": "1.11.0",
                "detail": "vLLM 0.19.2rc1 CUDA OK",
            }
            with (
                patch("ocr_benchmark.preflight._read_linux_available_memory_gb", return_value=90.0),
                patch("ocr_benchmark.preflight._probe_vllm_docker_cuda", return_value=outdated_probe),
                patch("ocr_benchmark.preflight._probe_hf_repo", return_value=(True, "HTTP 200")),
            ):
                bad_report = run_preflight_checks(bench_cfg, [openthai_md, qwen38], use_docker=True)
                self.assertFalse(bad_report["ok"])
                self.assertFalse(bad_report["models"][0]["ok"])
                self.assertFalse(bad_report["models"][1]["ok"])

            valid_probe = {
                "ok": True,
                "cuda_available": True,
                "device_count": 1,
                "vllm_version": "0.32.0",
                "transformers_version": "5.19.0",
                "huggingface_hub_version": "1.25.0",
                "detail": "vLLM 0.32.0 CUDA OK",
            }
            with (
                patch("ocr_benchmark.preflight._read_linux_available_memory_gb", return_value=90.0),
                patch("ocr_benchmark.preflight._probe_vllm_docker_cuda", return_value=valid_probe),
                patch("ocr_benchmark.preflight._probe_hf_repo", return_value=(True, "HTTP 200")),
            ):
                ok_report = run_preflight_checks(bench_cfg, [openthai_md, qwen38], use_docker=True)
                self.assertTrue(ok_report["ok"])
                self.assertTrue(ok_report["models"][0]["ok"])
                self.assertTrue(ok_report["models"][1]["ok"])

    def test_preflight_reports_exact_easyocr_import_error(self) -> None:
        from ocr_benchmark.preflight import _probe_local_engine

        fake_docling = MagicMock()

        def _fail_on_easyocr(name: str, *args, **kwargs):
            if name == "easyocr":
                raise RuntimeError("operator torchvision::nms does not exist")
            return fake_docling

        clean_env = {k: v for k, v in os.environ.items() if k not in {"USER", "LOGNAME"}}
        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.dict(sys.modules, {"docling": fake_docling}),
            patch("builtins.__import__", side_effect=_fail_on_easyocr),
        ):
            res = _probe_local_engine("docling_easyocr")
            self.assertFalse(res["ok"])
            self.assertIn("RuntimeError", res["detail"])
            self.assertIn("torchvision::nms", res["detail"])
            self.assertEqual(os.environ.get("USER"), "ocr")
            self.assertEqual(os.environ.get("LOGNAME"), "ocr")


class TestTwoTrackTableReEvalAndBBoxOverlay(unittest.TestCase):
    def test_latex_table_cell_merging_and_adaptive_grid_order(self) -> None:
        latex_pred = r"""
\begin{tabular}{|c|p{6cm}|c|}
\hline
1. & \textbf{กลไกการรองรับ} & 1 หลักสูตร \\
   & ทักษะด้านดิจิทัลที่มีมาตรฐาน & \\
\hline
2. & การพัฒนาบุคลากรภาครัฐ & 500 คน \\
\hline
\end{tabular}
"""
        gt_row_major = "1. กลไกการรองรับทักษะด้านดิจิทัลที่มีมาตรฐาน 1 หลักสูตร 2. การพัฒนาบุคลากรภาครัฐ 500 คน"
        gt_col_major = "1. 2. กลไกการรองรับทักษะด้านดิจิทัลที่มีมาตรฐาน การพัฒนาบุคลากรภาครัฐ 1 หลักสูตร 500 คน"

        pm_row, _, pred_row_norm, _ = evaluate_page("doc_tbl_row", "tables", gt_row_major, latex_pred, latency_ms=50.0)
        self.assertAlmostEqual(pm_row.cer, 0.0, places=5)
        self.assertAlmostEqual(pm_row.word_f1, 1.0, places=5)
        self.assertEqual(pm_row.table_order_mode, "row_major")
        self.assertEqual(pm_row.pred_table_count, 1)
        self.assertTrue(pm_row.pred_table_valid)
        self.assertIsNone(pm_row.teds)  # Flat GT -> Conditional TEDS is N/A
        self.assertEqual(pred_row_norm, gt_row_major)

        pm_col, _, pred_col_norm, _ = evaluate_page("doc_tbl_col", "tables", gt_col_major, latex_pred, latency_ms=50.0)
        self.assertAlmostEqual(pm_col.cer, 0.0, places=5)
        self.assertAlmostEqual(pm_col.word_f1, 1.0, places=5)
        self.assertEqual(pm_col.table_order_mode, "col_major")
        self.assertEqual(pred_col_norm, gt_col_major)

    def test_latex_multirow_multicolumn_and_escaped_symbols(self) -> None:
        latex_pred = r"""
\begin{table}[ht]
\centering
\begin{tabular}{|c|l|c|}
\toprule
\multicolumn{2}{|c|}{รายการ \& งบประมาณ 100\%} & จำนวน \\
\midrule
\multirow{2}{*}{หมวด 1} & ค่าใช้จ่ายดำเนินงาน & 1,000 \\
 & ค่าวัสดุสำนักงาน & 500 \\
\bottomrule
\end{tabular}
\end{table}
"""
        cleaned = normalize_thai_ocr_text(latex_pred, strip_markup=True)
        self.assertEqual(cleaned, "รายการ & งบประมาณ 100% จำนวน หมวด 1 ค่าใช้จ่ายดำเนินงาน 1,000 ค่าวัสดุสำนักงาน 500")
        _, tables = extract_tables_and_segments(latex_pred)
        self.assertEqual(len(tables), 1)
        self.assertTrue(tables[0].is_valid)
        html_out = tables[0].to_canonical_html()
        self.assertIn('colspan="2"', html_out)
        self.assertIn('rowspan="2"', html_out)

    def test_relocated_span_not_flagged_as_true_deletion(self) -> None:
        gt = "ส่วนหัวเอกสารราชการ รายละเอียดเนื้อหาสำคัญท้ายตาราง"
        pred = "รายละเอียดเนื้อหาสำคัญท้ายตาราง ส่วนหัวเอกสารราชการ"
        pm, gt_n, pred_n, opcodes = evaluate_page("doc_reloc", "forms", gt, pred, latency_ms=40.0)
        self.assertAlmostEqual(pm.word_f1, 1.0, places=4)
        self.assertEqual(pm.true_deletions, 0)
        self.assertGreater(pm.relocated_chars, 0)

        spans = build_diff_spans(gt_n, pred_n, opcodes)
        self.assertTrue(any(sp["op"] == "relocated_del" for sp in spans))
        self.assertTrue(any(sp["op"] == "relocated_ins" for sp in spans))
        self.assertFalse(any(sp["op"] == "delete" and sp["gt"].strip() for sp in spans))

    def test_teds_and_teds_struct(self) -> None:
        latex_tbl = r"""
\begin{tabular}{|l|c|}
\hline
หัวข้อ & จำนวน \\
\hline
รายการ ก & 10 \\
\hline
\end{tabular}
"""
        html_exact = "<table><tr><th>หัวข้อ</th><th>จำนวน</th></tr><tr><td>รายการ ก</td><td>10</td></tr></table>"
        html_diff_text = "<table><tr><th>หัวข้อ</th><th>จำนวน</th></tr><tr><td>รายการ ข</td><td>99</td></tr></table>"
        html_diff_struct = "<table><tr><td>หัวข้อ</td></tr><tr><td>รายการ ก</td></tr></table>"

        _, t_latex = extract_tables_and_segments(latex_tbl)
        _, t_exact = extract_tables_and_segments(html_exact)
        _, t_diff_txt = extract_tables_and_segments(html_diff_text)
        _, t_diff_str = extract_tables_and_segments(html_diff_struct)

        teds_eq, teds_s_eq = compute_teds_score(t_exact, t_latex)
        self.assertAlmostEqual(teds_eq, 1.0, places=5)
        self.assertAlmostEqual(teds_s_eq, 1.0, places=5)

        teds_dt, teds_s_dt = compute_teds_score(t_diff_txt, t_latex)
        self.assertAlmostEqual(teds_s_dt, 1.0, places=5)
        self.assertLess(teds_dt, 1.0)
        self.assertGreater(teds_dt, 0.5)

        teds_ds, teds_s_ds = compute_teds_score(t_diff_str, t_latex)
        self.assertLess(teds_s_ds, 1.0)
        self.assertLess(teds_ds, 1.0)

    def test_document_bbox_overlay_and_offline_reevaluate_cli(self) -> None:
        from ocr_benchmark._png import decode_png_rgb, encode_rgb_png

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            run_dir = tmp_path / "out" / "run_legacy_reeval"
            model_dir = run_dir / "models" / "openthai-ocr-md-2.1"
            model_dir.mkdir(parents=True, exist_ok=True)
            img_path = tmp_path / "sample_doc.png"

            # Draw synthetic 600x400 white document PNG with dark text bars & an angled stamp strip
            img_w, img_h = 600, 400
            rgb = bytearray(bytes((255, 255, 255)) * (img_w * img_h))
            for y in range(40, 68):
                for x in range(40, 260):
                    rgb[(y * img_w + x) * 3 : (y * img_w + x) * 3 + 3] = b"\x14\x14\x14"
            for y in range(100, 128):
                for x in range(40, 320):
                    rgb[(y * img_w + x) * 3 : (y * img_w + x) * 3 + 3] = b"\x14\x14\x14"
            for y in range(160, 188):
                for x in range(40, 280):
                    rgb[(y * img_w + x) * 3 : (y * img_w + x) * 3 + 3] = b"\x14\x14\x14"
            for x in range(350, 520):
                y_center = int(275 - (x - 350) * 0.18)
                for y in range(y_center - 12, y_center + 12):
                    rgb[(y * img_w + x) * 3 : (y * img_w + x) * 3 + 3] = b"\x1e\x1e\x1e"
            img_path.write_bytes(encode_rgb_png(img_w, img_h, rgb))

            gt_text = "ประกาศกระทรวงดิจิทัล กลไกการรองรับทักษะด้านดิจิทัลที่มีมาตรฐาน 1 หลักสูตร"
            pred_latex = (
                "ประกาศกระทรวงดิจิทัล\n"
                "\\begin{tabular}{|l|c|}\n\\hline\n"
                "กลไกการรองรับ & 1 หลักสูตร \\\\\n"
                "ทักษะด้านดิจิทัลที่มีมาตรฐาน & \\\\\n"
                "\\hline\n\\end{tabular}"
            )

            # 1. Test native box overlay + rotated polygon rendering
            pm_ok, gt_n, pred_n, ops = evaluate_page("doc_001", "tables", gt_text, pred_latex, latency_ms=110.0)
            native_boxes = [
                {"text": "ประกาศกระทรวงดิจิทัล", "bbox": [40, 40, 260, 68], "coord_mode": "pixel"},
                {"text": "กลไกการรองรับทักษะด้านดิจิทัลที่มีมาตรฐาน", "bbox": [40, 100, 320, 128], "coord_mode": "pixel"},
                {"text": "อ่านผิดบางคำ", "polygon": [[350, 260], [520, 230], [526, 260], [356, 290]], "coord_mode": "pixel"},
            ]
            art_native = render_page_diff_artifacts(
                run_dir=run_dir,
                model_name="openthai-ocr-md-2.1",
                sample_index=0,
                source_image_path=img_path,
                page_metrics=pm_ok,
                gt_raw=gt_text,
                pred_raw=pred_latex,
                gt_norm=gt_n,
                pred_norm=pred_n,
                opcodes=ops,
                pred_boxes=native_boxes,
            )
            self.assertTrue(art_native["annotated_path"].exists())
            self.assertTrue(art_native["png_path"].exists())
            decoded = decode_png_rgb(art_native["annotated_path"])
            self.assertIsNotNone(decoded)
            _, _, ann_rgb = decoded  # type: ignore[misc]
            has_green = False
            has_red = False
            for idx in range(0, len(ann_rgb), 3):
                r, g, b = ann_rgb[idx], ann_rgb[idx + 1], ann_rgb[idx + 2]
                if g > r + 40 and g > b + 40:
                    has_green = True
                if r > g + 40 and r > b + 40:
                    has_red = True
                if has_green and has_red:
                    break
            self.assertTrue(has_green and has_red)

            # 2. Simulate legacy predictions.jsonl (inflated CER & missing new Track 1/2 fields) and run --re-evaluate
            legacy_rec = {
                "sample_index": 0,
                "doc_id": "doc_001",
                "config_name": "tables",
                "image_path": str(img_path),
                "ground_truth": gt_text,
                "prediction": pred_latex,
                "gt_norm": gt_text,
                "pred_norm": pred_latex,
                "metrics": {
                    "doc_id": "doc_001",
                    "config_name": "tables",
                    "gt_chars": len(gt_text),
                    "pred_chars": len(pred_latex),
                    "char_edits": 45,
                    "deletions": 20,
                    "insertions": 45,
                    "substitutions": 0,
                    "cer": 0.65,
                    "raw_cer": 0.65,
                    "char_accuracy_pct": 35.0,
                    "thai_wer": 0.60,
                    "word_edits": 6,
                    "gt_words": 10,
                    "completeness_ratio": 1.4,
                    "recall_warning": False,
                    "latency_ms": 110.0,
                    "success": True,
                },
            }
            (model_dir / "predictions.jsonl").write_text(json.dumps(legacy_rec, ensure_ascii=False) + "\n", encoding="utf-8")

            bench_cfg = OCRBenchmarkConfig(
                data_dir=str(tmp_path / "data"),
                output_dir=str(tmp_path / "out"),
                save_diff_images=True,
                worst_k_images=2,
            )
            res = re_evaluate_run(bench_cfg, run_id="run_legacy_reeval")
            self.assertEqual(res["models_re_evaluated"], ["openthai-ocr-md-2.1"])
            m_out = res["results"][0]["metrics"]
            self.assertAlmostEqual(m_out["micro_cer"], 0.0, places=5)
            self.assertAlmostEqual(m_out["micro_word_f1"], 1.0, places=5)
            self.assertEqual(m_out["total_true_deletions"], 0)
            self.assertIsNone(m_out["avg_teds"])
            self.assertAlmostEqual(m_out["table_parse_validity_pct"], 100.0, places=1)

            report_txt = (run_dir / "benchmark_report.md").read_text(encoding="utf-8")
            self.assertIn("แกนที่ 1", report_txt)
            self.assertIn("แกนที่ 2", report_txt)
            self.assertIn("Word F1", report_txt)
            self.assertIn("TEDS", report_txt)
            safe_slug = sanitize_slug("openthai-ocr-md-2.1")
            self.assertTrue((run_dir / "diff_images" / safe_slug / "annotated_pages").is_dir())
            self.assertTrue((run_dir / "diff_images" / safe_slug / "worst_10").is_dir())

    def test_annotation_tags_leader_dots_and_hyphens_normalization(self) -> None:
        gt_raw = (
            "ข้อ [1] ชื่อหน่วยงาน........................ ตำแหน่ง - วันที่ 1 - 5 มกราคม 2569 "
            "ลงชื่อ [SIGNED] [QRCODE] [STAMP: กรมการปกครอง]"
        )
        pred_raw = "ข้อ [1] ชื่อหน่วยงาน... ตำแหน่ง วันที่ 1–5 มกราคม 2569 ลงชื่อ"
        pm, gt_n, pred_n, _ = evaluate_page("doc_clean_01", "forms", gt_raw, pred_raw, latency_ms=45.0)
        self.assertEqual(gt_n, pred_n)
        self.assertIn("[1]", gt_n)
        self.assertNotIn("SIGNED", gt_n)
        self.assertNotIn("QRCODE", gt_n)
        self.assertNotIn("STAMP", gt_n)
        self.assertAlmostEqual(pm.cer, 0.0, places=5)
        self.assertAlmostEqual(pm.thai_wer, 0.0, places=5)
        self.assertAlmostEqual(pm.word_f1, 1.0, places=5)

        gt_tbl_flat = "รายการ ยอดเงิน 1. งบดำเนินการ 1,000 2. งบลงทุน"
        pred_latex = r"""
\begin{tabular}{|l|c|}
\hline
รายการ & ยอดเงิน \\
\hline
1. งบดำเนินการ & 1,000 \\
2. งบลงทุน & - \\
\hline
\end{tabular}
[SIGNED] ........
"""
        pm_tbl, _, pred_tbl_n, _ = evaluate_page("doc_clean_02", "tables", gt_tbl_flat, pred_latex, latency_ms=55.0)
        self.assertEqual(pred_tbl_n, gt_tbl_flat)
        self.assertAlmostEqual(pm_tbl.cer, 0.0, places=5)
        self.assertAlmostEqual(pm_tbl.word_f1, 1.0, places=5)

    def test_ground_truth_ui_edit_updates_all_models_and_overlays(self) -> None:
        from dataclasses import asdict
        from ocr_benchmark._png import encode_rgb_png
        from ocr_benchmark.dataset import load_gt_overrides, prepare_benchmark_dataset

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "data"
            out_dir = tmp_path / "out"
            run_dir = out_dir / "run_gt_edit"
            run_dir_2 = out_dir / "run_gt_edit_2"
            img_path = tmp_path / "page.png"
            img_path.write_bytes(encode_rgb_png(160, 100, bytearray(b"\xff\xff\xff" * (160 * 100))))

            doc_id = "forms/doc_edit_01"
            old_gt = "ข้อความต้นฉบับที่ผิด"
            corrected_gt = "ข้อความราชการที่ถูกต้องครบถ้วน"
            m1 = OCRModelSpec(name="tesseract5-tha", display_name="Tesseract 5", engine_type="mock")
            m2 = OCRModelSpec(name="openthai-ocr-md-2.1", display_name="OpenThai MD 2.1", engine_type="mock")

            for target_run in (run_dir, run_dir_2):
                for m_spec, pred_txt in ((m1, "ข้อความราชการที่อ่านเพี้ยน"), (m2, corrected_gt)):
                    mdir = target_run / "models" / sanitize_slug(m_spec.name)
                    mdir.mkdir(parents=True, exist_ok=True)
                    pm, gn, pn, _ = evaluate_page(doc_id, "forms", old_gt, pred_txt, latency_ms=80.0)
                    rec = {
                        "sample_index": 0,
                        "doc_id": doc_id,
                        "config_name": "forms",
                        "image_path": str(img_path),
                        "ground_truth": old_gt,
                        "prediction": pred_txt,
                        "gt_norm": gn,
                        "pred_norm": pn,
                        "metrics": asdict(pm),
                    }
                    (mdir / "predictions.jsonl").write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")

            bench_cfg = OCRBenchmarkConfig(
                sample_size=1,
                data_dir=str(data_dir),
                output_dir=str(out_dir),
                save_diff_images=True,
                worst_k_images=1,
            )
            ctrl = BenchmarkUIController(
                bench_config=bench_cfg,
                models={m1.name: m1, m2.name: m2},
                initial_run_id="run_gt_edit",
            )
            server = create_stdlib_http_server(ctrl, host="127.0.0.1", port=0)
            srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
            srv_thread.start()
            try:
                base = f"http://127.0.0.1:{server.server_address[1]}"

                # Query-param diff endpoint handles doc_id with slash
                q_diff = json.loads(
                    _urlopen_local(
                        f"{base}/api/page-diff?doc_id={urllib.parse.quote(doc_id, safe='')}&run_id=run_gt_edit&model=openthai-ocr-md-2.1"
                    ).read().decode("utf-8")
                )
                self.assertEqual(q_diff["doc_id"], doc_id)

                # Empty GT must be rejected with HTTP 400
                bad_req = urllib.request.Request(
                    f"{base}/api/ground-truth",
                    data=json.dumps({"doc_id": doc_id, "run_id": "run_gt_edit", "ground_truth": "   "}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    _urlopen_local(bad_req)
                self.assertEqual(ctx.exception.code, 400)

                # Valid GT update via /api/ground-truth re-scores both models across both runs & persists override
                ok_req = urllib.request.Request(
                    f"{base}/api/ground-truth",
                    data=json.dumps({
                        "doc_id": doc_id,
                        "run_id": "run_gt_edit",
                        "model": "openthai-ocr-md-2.1",
                        "ground_truth": corrected_gt,
                        "apply_all_runs": True,
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                resp = json.loads(_urlopen_local(ok_req).read().decode("utf-8"))
                self.assertTrue(resp["ok"])
                self.assertEqual(set(resp["models_updated"]), {"tesseract5-tha", "openthai-ocr-md-2.1"})
                self.assertEqual(set(resp["runs_updated"]), {"run_gt_edit", "run_gt_edit_2"})
                self.assertTrue(resp["diff"]["gt_edited"])
                self.assertEqual(resp["diff"]["ground_truth_original"], old_gt)
                self.assertAlmostEqual(resp["diff"]["metrics"]["cer"], 0.0, places=5)
                self.assertTrue(resp["diff"]["annotated_image_url"].startswith("/api/media/"))

                for target_run in (run_dir, run_dir_2):
                    lb = json.loads((target_run / "leaderboard.json").read_text(encoding="utf-8"))
                    by_name = {item["model"]["name"]: item for item in lb["models"]}
                    self.assertAlmostEqual(by_name["openthai-ocr-md-2.1"]["metrics"]["micro_cer"], 0.0, places=5)
                    self.assertGreater(by_name["tesseract5-tha"]["metrics"]["micro_cer"], 0.0)

                overrides = load_gt_overrides(data_dir)
                self.assertIn(doc_id, overrides)
                self.assertEqual(overrides[doc_id]["ground_truth"], corrected_gt)

                # Confirm cached synthetic sample loader applies persistent override cleanly
                samples, _ = prepare_benchmark_dataset(bench_cfg, synthetic_fallback=True, limit=1)
                self.assertEqual(len(samples), 1)
            finally:
                server.shutdown()
                server.server_close()

    def test_docling_engine_serializes_concurrent_calls_and_config_concurrency_1(self) -> None:
        import time
        import types

        root = Path(__file__).resolve().parent.parent
        for cfg_name in ("ocr_models.yaml", "ocr_models.json"):
            _, models = load_ocr_config(root / "configs" / cfg_name)
            docling_spec = models["docling-easyocr"]
            self.assertEqual(docling_spec.concurrency, 1, msg=f"{cfg_name} must set concurrency=1")

        yaml_text = (root / "configs" / "ocr_models.yaml").read_text(encoding="utf-8")
        docling_yaml_block = yaml_text.split('name: "docling-easyocr"', 1)[1].split("- name:", 1)[0]
        self.assertIn("concurrency: 1", docling_yaml_block)

        spec = OCRModelSpec(
            name="docling-easyocr",
            display_name="Docling + EasyOCR",
            engine_type="docling_easyocr",
            concurrency=1,
            engine_options={"lang": ["th", "en"], "use_gpu": False},
        )
        engine = DoclingEasyOCREngine(spec)

        state_lock = threading.Lock()
        in_flight = 0
        max_in_flight = 0
        init_count = 0

        class _FakeDoc:
            pages: dict[int, object] = {}

            def export_to_markdown(self) -> str:
                return "เอกสารทดสอบ"

            def iterate_items(self) -> list[tuple[object, int]]:
                return []

        class _FakeResult:
            document = _FakeDoc()

        class _FakeDocumentConverter:
            def __init__(self, **_kwargs: object) -> None:
                nonlocal init_count, in_flight, max_in_flight
                with state_lock:
                    init_count += 1
                    in_flight += 1
                    max_in_flight = max(max_in_flight, in_flight)
                    if in_flight > 1:
                        raise AssertionError(
                            "Artifact of type=precompile already registered in mega-cache artifact factory"
                        )
                time.sleep(0.02)
                with state_lock:
                    in_flight -= 1

            def convert(self, _path: str) -> _FakeResult:
                nonlocal in_flight, max_in_flight
                with state_lock:
                    in_flight += 1
                    max_in_flight = max(max_in_flight, in_flight)
                    if in_flight > 1:
                        raise AssertionError(
                            "Artifact of type=precompile already registered in mega-cache artifact factory"
                        )
                time.sleep(0.03)
                with state_lock:
                    in_flight -= 1
                return _FakeResult()

        base_models_mod = types.ModuleType("docling.datamodel.base_models")
        base_models_mod.InputFormat = types.SimpleNamespace(PDF="pdf", IMAGE="image")  # type: ignore[attr-defined]
        pipe_opts_mod = types.ModuleType("docling.datamodel.pipeline_options")
        pipe_opts_mod.EasyOcrOptions = lambda **kw: kw  # type: ignore[attr-defined]
        pipe_opts_mod.PdfPipelineOptions = lambda: types.SimpleNamespace()  # type: ignore[attr-defined]
        doc_conv_mod = types.ModuleType("docling.document_converter")
        doc_conv_mod.DocumentConverter = _FakeDocumentConverter  # type: ignore[attr-defined]
        doc_conv_mod.ImageFormatOption = lambda **kw: kw  # type: ignore[attr-defined]
        doc_conv_mod.PdfFormatOption = lambda **kw: kw  # type: ignore[attr-defined]

        fake_modules = {
            "docling": types.ModuleType("docling"),
            "docling.datamodel": types.ModuleType("docling.datamodel"),
            "docling.datamodel.base_models": base_models_mod,
            "docling.datamodel.pipeline_options": pipe_opts_mod,
            "docling.document_converter": doc_conv_mod,
        }

        async def _run_batch() -> list[object]:
            return await asyncio.gather(
                *(engine.predict_page(Path(f"page_{i}.png"), spec, 10.0) for i in range(4))
            )

        with patch.dict(sys.modules, fake_modules):
            preds = asyncio.run(_run_batch())

        self.assertEqual(init_count, 1)
        self.assertEqual(max_in_flight, 1)
        for pred in preds:
            self.assertTrue(pred.success, msg=getattr(pred, "error", ""))
            self.assertEqual(pred.text, "เอกสารทดสอบ")

        from ocr_benchmark.lifecycle import pull_model_weights

        with tempfile.TemporaryDirectory() as tmp:
            with patch("ocr_benchmark.lifecycle.shutil.which", return_value=None):
                pull_res = pull_model_weights(spec, Path(tmp))
            self.assertTrue(pull_res.cache_dir.exists())

    def test_typhoon_truncated_json_salvage_dedup_and_full_prompt_config(self) -> None:
        from ocr_benchmark.engines import _extract_typhoon_text_and_boxes

        root = Path(__file__).resolve().parent.parent
        for cfg_name in ("ocr_models.yaml", "ocr_models.json"):
            _, models = load_ocr_config(root / "configs" / cfg_name)
            ty_spec = models["typhoon-ocr-2"]
            self.assertIn("Final output must be a single JSON object.", ty_spec.user_prompt)
            self.assertIn("3) For 'table', format text as HTML.", ty_spec.user_prompt)
            self.assertIn("--mm-processor-kwargs", ty_spec.vllm_serve_args)
            self.assertEqual(ty_spec.extra_body.get("repetition_penalty"), 1.05)
            self.assertEqual(ty_spec.concurrency, 4)

        yaml_text = (root / "configs" / "ocr_models.yaml").read_text(encoding="utf-8")
        ty_yaml_block = yaml_text.split('name: "typhoon-ocr-2"', 1)[1].split("- name:", 1)[0]
        self.assertIn("Final output must be a single JSON object.", ty_yaml_block)
        self.assertIn("--mm-processor-kwargs", ty_yaml_block)
        self.assertIn("concurrency: 4", ty_yaml_block)

        loop_obj = '{"bbox": [100, 150, 700, 190], "category": "text", "text": "เรื่อง การเบิกจ่ายงบประมาณซ้ำซ้อน"}'
        truncated_json = (
            "```json\n[\n"
            '  {"bbox": [400, 40, 600, 80], "category": "title", "text": "บันทึกข้อความ"},\n'
            '  {"bbox": [10, 20, 200, 90], "category": "figure", "text": ""},\n'
            + ",\n".join([loop_obj] * 10)
            + ',\n  {"bbox": [120, 300, 800, 340], "category": "text", "text": "ขอแสดงความนับถือ'
        )
        extracted_text, boxes = _extract_typhoon_text_and_boxes(truncated_json)
        self.assertIn("บันทึกข้อความ", extracted_text)
        self.assertIn("เรื่อง การเบิกจ่ายงบประมาณซ้ำซ้อน", extracted_text)
        self.assertIn("ขอแสดงความนับถือ", extracted_text)
        self.assertEqual(extracted_text.count("เรื่อง การเบิกจ่ายงบประมาณซ้ำซ้อน"), 1)
        self.assertNotIn('"bbox"', extracted_text)
        self.assertNotIn('"category"', extracted_text)
        self.assertGreaterEqual(len(boxes), 3)
        self.assertTrue(all(b.get("coord_mode") == "norm_1000" for b in boxes))

        fig_only_text, fig_only_boxes = _extract_typhoon_text_and_boxes(
            '[{"bbox": [10, 20, 300, 400], "category": "figure", "text": ""}]'
        )
        self.assertEqual(fig_only_text, "")
        self.assertEqual(fig_only_boxes, [])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "data"
            out_dir = tmp_path / "out"
            run_id = "run_typhoon_salvage"
            model_dir = out_dir / run_id / "models" / "typhoon-ocr-2"
            model_dir.mkdir(parents=True, exist_ok=True)
            data_dir.mkdir(parents=True, exist_ok=True)

            from dataclasses import asdict

            gt_text = "บันทึกข้อความ\nเรื่อง การเบิกจ่ายงบประมาณซ้ำซ้อน\nขอแสดงความนับถือ"
            initial_pm, _, _, _ = evaluate_page(
                doc_id="doc_typhoon_1",
                config_name="budget",
                gt_raw=gt_text,
                pred_raw=truncated_json,
                latency_ms=1200.0,
                success=True,
            )
            self.assertGreater(initial_pm.cer, 0.5)
            rec = {
                "sample_index": 0,
                "doc_id": "doc_typhoon_1",
                "config_name": "budget",
                "image_path": str(tmp_path / "missing.png"),
                "ground_truth": gt_text,
                "ground_truth_table": "",
                "prediction": truncated_json,
                "pred_boxes": [],
                "metrics": asdict(initial_pm),
            }
            (model_dir / "predictions.jsonl").write_text(
                json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            (out_dir / run_id / "sample_manifest_100.json").write_text(
                json.dumps(
                    {
                        "dataset_id": "narawit16/thai-govern-test-ocr",
                        "total_human_verified_found": 1,
                        "sample_size": 1,
                        "samples": [{"sample_index": 0, "doc_id": "doc_typhoon_1", "ground_truth": gt_text}],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            cfg = OCRBenchmarkConfig(data_dir=str(data_dir), output_dir=str(out_dir), save_diff_images=False)
            res = re_evaluate_run(bench_config=cfg, run_id=run_id, save_diffs=False)
            ty_entry = next(m for m in res["results"] if m["model"]["name"] == "typhoon-ocr-2")
            self.assertAlmostEqual(ty_entry["metrics"]["micro_cer"], 0.0, places=5)

            rewritten = json.loads((model_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(rewritten["prediction_raw"], truncated_json)
            self.assertEqual(rewritten["prediction"], gt_text)

    def test_visualizer_prefers_bilingual_thai_latin_fonts_and_preserves_clusters(self) -> None:
        from ocr_benchmark.visualizer import (
            _THAI_FONT_CANDIDATES,
            _split_script_runs,
            _split_thai_wrap_chunks,
        )

        loma_idx = next(i for i, p in enumerate(_THAI_FONT_CANDIDATES) if "Loma.otf" in p)
        noto_idx = next(i for i, p in enumerate(_THAI_FONT_CANDIDATES) if "NotoSansThai-Regular.ttf" in p)
        droid_idx = next(i for i, p in enumerate(_THAI_FONT_CANDIDATES) if "DroidSansThai.ttf" in p)
        self.assertLess(loma_idx, noto_idx)
        self.assertLess(loma_idx, droid_idx)

        runs = _split_script_runs("CER: 2.5% เอกสาร 2569")
        self.assertEqual(runs, [(False, "CER: 2.5% "), (True, "เอกสาร"), (False, " 2569")])

        chunks = _split_thai_wrap_chunks("เจ้าหน้าที่เที่ยงธรรม", target_len=12)
        self.assertTrue(all(not c[0] in "\u0e31\u0e34\u0e35\u0e36\u0e37\u0e38\u0e39\u0e47\u0e48\u0e49\u0e4a\u0e4b\u0e4c" for c in chunks))
        self.assertEqual("".join(chunks), "เจ้าหน้าที่เที่ยงธรรม")

    def test_paired_bootstrap_ci_cer_and_teds(self) -> None:
        from dataclasses import asdict
        from llm_benchmark.monitor import diagnose_bottleneck, summarize_system_samples
        from ocr_benchmark.metrics import compute_paired_bootstrap_ci
        from ocr_benchmark.report import build_model_result_payload, save_leaderboard_and_report

        recs_best: list[dict[str, object]] = []
        recs_tie: list[dict[str, object]] = []
        recs_worse: list[dict[str, object]] = []
        for i in range(30):
            doc_id = f"doc_{i:03d}"
            gt_chars = 100
            recs_best.append({
                "doc_id": doc_id,
                "metrics": {
                    "doc_id": doc_id,
                    "char_edits": 2 + (i % 2),
                    "gt_chars": gt_chars,
                    "teds": 0.90 if i % 2 == 0 else None,
                },
            })
            recs_tie.append({
                "doc_id": doc_id,
                "metrics": {
                    "doc_id": doc_id,
                    "char_edits": 2 + (i % 2),
                    "gt_chars": gt_chars,
                    "teds": 0.90 if i % 2 == 0 else None,
                },
            })
            recs_worse.append({
                "doc_id": doc_id,
                "metrics": {
                    "doc_id": doc_id,
                    "char_edits": 15 + (i % 3),
                    "gt_chars": gt_chars,
                    "teds": 0.55 if i % 2 == 0 else None,
                },
            })

        ci_res = compute_paired_bootstrap_ci(
            {"best-model": recs_best, "tie-model": recs_tie, "worse-model": recs_worse},
            baseline_model="best-model",
            n_resamples=500,
            seed=42,
        )
        self.assertEqual(ci_res["baseline_model"], "best-model")
        best_cer = ci_res["models"]["best-model"]["cer"]
        self.assertLessEqual(best_cer["ci_low"], best_cer["estimate"])
        self.assertLessEqual(best_cer["estimate"], best_cer["ci_high"])
        best_teds = ci_res["models"]["best-model"]["teds"]
        self.assertIsNotNone(best_teds)
        self.assertAlmostEqual(best_teds["mean"], 0.90, places=5)

        worse_paired = ci_res["models"]["worse-model"]["paired_vs_baseline"]
        self.assertTrue(worse_paired["cer"]["significant"])
        self.assertGreater(worse_paired["cer"]["ci_low"], 0.0)
        self.assertLess(worse_paired["cer"]["p_value"], 0.01)
        self.assertTrue(worse_paired["teds"]["significant"])
        self.assertLess(worse_paired["teds"]["ci_high"], 0.0)

        tie_paired = ci_res["models"]["tie-model"]["paired_vs_baseline"]
        self.assertFalse(tie_paired["cer"]["significant"])
        self.assertFalse(tie_paired["teds"]["significant"])

        # Verify save_leaderboard_and_report picks up predictions.jsonl and emits CI table
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_ci"
            for name, recs in (("best-model", recs_best), ("worse-model", recs_worse)):
                m_dir = run_dir / "models" / name
                m_dir.mkdir(parents=True, exist_ok=True)
                (m_dir / "predictions.jsonl").write_text(
                    "\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8"
                )
            sys_sum = summarize_system_samples([])
            bneck = diagnose_bottleneck(sys_sum)
            m_best = OCRModelSpec(name="best-model", display_name="Best", engine_type="mock")
            m_worse = OCRModelSpec(name="worse-model", display_name="Worse", engine_type="mock")
            agg_best = aggregate_model_metrics([evaluate_page("d", "c", "ก" * 100, "ก" * 98 + "ขข", 10.0)[0]], 1.0)
            agg_worse = aggregate_model_metrics([evaluate_page("d", "c", "ก" * 100, "ก" * 85 + "ข" * 15, 10.0)[0]], 1.0)
            written = save_leaderboard_and_report(
                run_dir=run_dir,
                run_id="run_ci",
                bench_config=OCRBenchmarkConfig(),
                manifest={"dataset_id": "ds", "sample_size": 30, "total_human_verified_found": 30},
                model_results=[
                    build_model_result_payload(m_best, agg_best, sys_sum, bneck, {}, run_dir, run_dir),
                    build_model_result_payload(m_worse, agg_worse, sys_sum, bneck, {}, run_dir, run_dir),
                ],
            )
            lb = json.loads(written["leaderboard_json"].read_text(encoding="utf-8"))
            self.assertIn("bootstrap_ci", lb)
            self.assertEqual(lb["bootstrap_ci"]["baseline_model"], "best-model")
            report_md = written["report_md"].read_text(encoding="utf-8")
            self.assertIn("Paired Bootstrap 95% CI", report_md)
            self.assertIn("ΔCER vs #1", report_md)

    def test_paddle_pp_structurev3_and_tablemagic_v2_html_teds_pipeline(self) -> None:
        import types
        from ocr_benchmark.engines import PaddleOCRV5ThaiEngine

        root = Path(__file__).resolve().parent.parent
        for cfg_name in ("ocr_models.yaml", "ocr_models.json"):
            _, models = load_ocr_config(root / "configs" / cfg_name)
            p_spec = models["paddleocr-ppocrv5-thai"]
            self.assertEqual(p_spec.engine_options.get("pipeline"), "pp_structurev3")
            self.assertIs(p_spec.engine_options.get("use_table_recognition"), True)

        yaml_text = (root / "configs" / "ocr_models.yaml").read_text(encoding="utf-8")
        p_yaml = yaml_text.split('name: "paddleocr-ppocrv5-thai"', 1)[1].split("- name:", 1)[0]
        self.assertIn('pipeline: "pp_structurev3"', p_yaml)
        self.assertIn("use_table_recognition: true", p_yaml)

        html_tbl = "<table><tr><td>รายการ</td><td>จำนวนเงิน</td></tr><tr><td>ค่าวัสดุ</td><td>1,500</td></tr></table>"

        recorded_v3_kwargs: dict[str, object] = {}

        class _FakePPStructureV3:
            def __init__(self, **kwargs: object) -> None:
                recorded_v3_kwargs.clear()
                recorded_v3_kwargs.update(kwargs)

            def predict(self, input: str) -> list[object]:  # noqa: A002
                return [
                    types.SimpleNamespace(
                        markdown={"markdown_texts": f"หัวข้อเอกสาร\n\n{html_tbl}"},
                        json={
                            "res": {
                                "overall_ocr_res": {
                                    "rec_texts": ["หัวข้อเอกสาร", "รายการ", "จำนวนเงิน", "ค่าวัสดุ", "1,500"],
                                    "rec_scores": [0.99] * 5,
                                    "rec_polys": [[[10, 10 + i * 30], [120, 10 + i * 30], [120, 30 + i * 30], [10, 30 + i * 30]] for i in range(5)],
                                }
                            }
                        },
                    )
                ]

        class _FakeTableV2:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def predict(self, input: str) -> list[object]:  # noqa: A002
                return [
                    types.SimpleNamespace(
                        json={
                            "res": {
                                "overall_ocr_res": {
                                    "rec_texts": ["หัวข้อตาราง", "ก", "ข"],
                                    "rec_scores": [0.98, 0.97, 0.96],
                                    "rec_polys": [
                                        [[10, 10], [200, 10], [200, 30], [10, 30]],
                                        [[20, 120], [80, 120], [80, 140], [20, 140]],
                                        [[100, 120], [160, 120], [160, 140], [100, 140]],
                                    ],
                                },
                                "table_res_list": [
                                    {
                                        "bbox": [10, 100, 500, 300],
                                        "pred_html": "<table><tr><td>ก</td><td>ข</td></tr></table>",
                                    }
                                ],
                            }
                        }
                    )
                ]

        class _FakePlainPaddle:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def predict(self, input: str) -> list[object]:  # noqa: A002
                return []

        fake_paddleocr = types.ModuleType("paddleocr")
        fake_paddleocr.PPStructureV3 = _FakePPStructureV3  # type: ignore[attr-defined]
        fake_paddleocr.TableRecognitionPipelineV2 = _FakeTableV2  # type: ignore[attr-defined]
        fake_paddleocr.PaddleOCR = _FakePlainPaddle  # type: ignore[attr-defined]

        with (
            patch.dict(sys.modules, {"paddleocr": fake_paddleocr}),
            patch("ocr_benchmark.engines.importlib.util.find_spec", return_value=object()),
        ):
            spec_v3 = OCRModelSpec(
                name="paddleocr-ppocrv5-thai",
                display_name="Paddle PP-StructureV3",
                engine_type="paddleocr_v5_thai",
                engine_options={"pipeline": "pp_structurev3", "use_table_recognition": True},
            )
            pred_v3 = asyncio.run(PaddleOCRV5ThaiEngine(spec_v3).predict_page(Path("p.png"), spec_v3, 10.0))
            self.assertIs(recorded_v3_kwargs.get("enable_mkldnn"), False)
            self.assertEqual(os.environ.get("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT"), "0")
            self.assertTrue(pred_v3.success, msg=pred_v3.error or "")
            self.assertIn("<table>", pred_v3.text)
            self.assertEqual(len(pred_v3.boxes), 5)

            gt_v3 = f"หัวข้อเอกสาร\n\n{html_tbl}"
            pm_v3, _, _, _ = evaluate_page("doc_p3", "budget", gt_v3, pred_v3.text, 50.0, gt_table_raw=html_tbl)
            self.assertEqual(pm_v3.pred_table_count, 1)
            self.assertIs(pm_v3.pred_table_valid, True)
            self.assertAlmostEqual(float(pm_v3.teds or 0.0), 1.0, places=5)
            self.assertAlmostEqual(pm_v3.cer, 0.0, places=5)

            spec_tv2 = OCRModelSpec(
                name="paddleocr-ppocrv5-thai",
                display_name="Paddle TableMagic v2",
                engine_type="paddleocr_v5_thai",
                engine_options={"pipeline": "table_v2", "use_table_recognition": True},
            )
            pred_tv2 = asyncio.run(PaddleOCRV5ThaiEngine(spec_tv2).predict_page(Path("p.png"), spec_tv2, 10.0))
            self.assertTrue(pred_tv2.success, msg=pred_tv2.error or "")
            self.assertTrue(pred_tv2.text.startswith("หัวข้อตาราง"))
            self.assertEqual(pred_tv2.text.count("ก"), 1)
            pm_tv2, _, _, _ = evaluate_page(
                "doc_tv2",
                "budget",
                "หัวข้อตาราง\n<table><tr><td>ก</td><td>ข</td></tr></table>",
                pred_tv2.text,
                50.0,
                gt_table_raw="<table><tr><td>ก</td><td>ข</td></tr></table>",
            )
            self.assertEqual(pm_tv2.pred_table_count, 1)
            self.assertAlmostEqual(float(pm_tv2.teds or 0.0), 1.0, places=5)

        from ocr_benchmark.engines import _rescale_boxes

        scaled = _rescale_boxes(
            [{"text": "ท", "polygon": [[10.0, 20.0], [50.0, 20.0], [50.0, 40.0], [10.0, 40.0]], "bbox": [10.0, 20.0, 50.0, 40.0]}],
            inv_scale=2.0,
        )
        self.assertEqual(scaled[0]["bbox"], [20.0, 40.0, 100.0, 80.0])
        self.assertEqual(scaled[0]["polygon"][2], [100.0, 80.0])

        class _MissingDocParser:
            def __init__(self, **_kwargs: object) -> None:
                raise RuntimeError("DependencyError: doc-parser group required")

        broken_paddleocr = types.ModuleType("paddleocr")
        broken_paddleocr.PPStructureV3 = _MissingDocParser  # type: ignore[attr-defined]
        broken_paddleocr.TableRecognitionPipelineV2 = _MissingDocParser  # type: ignore[attr-defined]
        broken_paddleocr.PaddleOCR = _FakePlainPaddle  # type: ignore[attr-defined]
        with patch.dict(sys.modules, {"paddleocr": broken_paddleocr}):
            fail_spec = OCRModelSpec(
                name="paddleocr-ppocrv5-thai",
                display_name="Paddle Missing DocParser",
                engine_type="paddleocr_v5_thai",
                engine_options={"pipeline": "pp_structurev3", "use_table_recognition": True},
            )
            fail_pred = asyncio.run(PaddleOCRV5ThaiEngine(fail_spec).predict_page(Path("p.png"), fail_spec, 10.0))
            self.assertFalse(fail_pred.success)
            self.assertIn("paddleocr[doc-parser]", fail_pred.error or "")

    def test_gb10_readiness_timeout_preflight_unified_memory_and_dockerfile(self) -> None:
        import types
        from llm_benchmark.monitor import BottleneckDiagnosis, SystemSummary
        from ocr_benchmark.config import OCRBenchmarkConfig, OCRModelSpec, load_ocr_config
        from ocr_benchmark.metrics import ModelAggregateMetrics
        from ocr_benchmark.preflight import _probe_local_engine
        from ocr_benchmark.report import save_leaderboard_and_report
        from ocr_benchmark.runner import run_single_model

        root = Path(__file__).resolve().parent.parent
        for cfg_name in ("ocr_models.yaml", "ocr_models.json"):
            _, models = load_ocr_config(root / "configs" / cfg_name)
            self.assertEqual(models["openthai2.0-qwen3.8-27b"].request_timeout_s, 600.0)
            self.assertIn("<table>", models["openthai2.0-qwen3.8-27b"].user_prompt)
            self.assertEqual(models["qwen36-35b-a3b-vlm"].concurrency, 4)
            self.assertEqual(models["qwen36-35b-a3b-vlm"].request_timeout_s, 600.0)
            self.assertIn("<table>", models["qwen36-35b-a3b-vlm"].user_prompt)
            self.assertEqual(models["paddleocr-ppocrv5-thai"].concurrency, 1)

        dockerfile_txt = (root / "docker" / "ocr" / "Dockerfile.pipelines.spark").read_text(encoding="utf-8")
        self.assertIn("paddleocr[doc-parser]>=3.0.0", dockerfile_txt)
        self.assertIn("from paddleocr import PPStructureV3", dockerfile_txt)

        # Preflight must reject paddleocr package missing PPStructureV3 / doc-parser
        no_v3_mod = types.ModuleType("paddleocr")
        with patch.dict(sys.modules, {"paddleocr": no_v3_mod}):
            pf_res = _probe_local_engine("paddleocr_v5_thai")
            self.assertFalse(pf_res["ok"])
            self.assertIn("PPStructureV3", pf_res["detail"])

        # Per-model request_timeout_s overrides bench_config.request_timeout_s in run_single_model
        recorded_timeouts: list[float] = []

        class _TimeoutSpyEngine:
            async def predict_page(self, image_path, spec, timeout_s, ground_truth_hint=""):
                recorded_timeouts.append(float(timeout_s))
                from ocr_benchmark.engines import OCRPagePrediction

                return OCRPagePrediction(success=True, text="ทดสอบ", latency_ms=5.0)

            async def close(self):
                return None

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_path = tmp_path / "p.png"
            img_path.write_bytes(b"png")
            from ocr_benchmark.dataset import OCRSample

            sample = OCRSample(
                sample_index=0,
                doc_id="doc_to_1",
                config_name="gov",
                split_name="test",
                image_path=str(img_path),
                ground_truth="ทดสอบ",
            )
            spec = OCRModelSpec(
                name="openthai2.0-qwen3.8-27b",
                display_name="OpenThai 27B",
                engine_type="mock",
                concurrency=1,
                request_timeout_s=600.0,
                purge_after_run=False,
            )
            bcfg = OCRBenchmarkConfig(
                data_dir=str(tmp_path / "data"),
                output_dir=str(tmp_path / "out"),
                warmup_pages=1,
                request_timeout_s=300.0,
                save_diff_images=False,
                purge_weights_after_model=False,
            )
            with patch("ocr_benchmark.runner.create_ocr_engine", return_value=_TimeoutSpyEngine()):
                asyncio.run(
                    run_single_model(
                        spec=spec,
                        samples=[sample],
                        bench_config=bcfg,
                        run_dir=tmp_path / "run_to",
                        run_id="run_to",
                        backend_override="mock",
                        use_docker=False,
                    )
                )
            self.assertEqual(recorded_timeouts, [600.0, 600.0])

            # Unified memory GPU (gpu_detected=True, vram_total=0) renders GB Unified instead of 0.0 GB VRAM
            unified_sys = SystemSummary(
                sample_count=1,
                cpu_avg_pct=10.0,
                cpu_peak_pct=20.0,
                ram_avg_pct=40.0,
                ram_peak_pct=45.0,
                ram_peak_used_gb=58.3,
                ram_total_gb=128.0,
                gpu_detected=True,
                gpu_name="NVIDIA GB10",
                gpu_count=1,
                gpu_util_avg_pct=50.0,
                gpu_util_peak_pct=80.0,
                gpu_mem_util_avg_pct=0.0,
                vram_peak_used_mb=0.0,
                vram_total_mb=0.0,
                vram_peak_pct=0.0,
                gpu_temp_peak_c=55.0,
                gpu_power_avg_w=60.0,
            )
            from dataclasses import asdict
            from ocr_benchmark.metrics import aggregate_model_metrics, evaluate_page

            pm, _, _, _ = evaluate_page(
                doc_id="doc_u1",
                config_name="gov",
                gt_raw="ทดสอบ",
                pred_raw="ทดสอบ",
                latency_ms=10.0,
                success=True,
            )
            agg = aggregate_model_metrics(pages=[pm], total_inference_s=0.01)
            written = save_leaderboard_and_report(
                run_dir=tmp_path / "run_unified",
                run_id="run_unified",
                bench_config=bcfg,
                manifest={"dataset_id": "ds", "total_human_verified_found": 1, "sample_size": 1},
                model_results=[
                    {
                        "model": {"name": "qwen36-35b-a3b-vlm", "display_name": "Qwen3.6"},
                        "metrics": asdict(agg),
                        "system": asdict(unified_sys),
                        "bottleneck": asdict(
                            BottleneckDiagnosis(
                                primary_bottleneck="Healthy",
                                severity="low",
                                explanation="OK",
                                recommendations=[],
                            )
                        ),
                        "commit": {"commit_id": "c1", "git_head": "abc"},
                        "diff_images_dir": "d",
                        "worst_10_dir": "w",
                    }
                ],
            )
            report_txt = written["report_md"].read_text(encoding="utf-8")
            self.assertIn("58.3 GB Unified", report_txt)
            self.assertNotIn("0.0 GB VRAM", report_txt)

    def test_unified_html_latex_grid_validity_levels_and_unnormalized_teds(self) -> None:
        from dataclasses import replace
        from datetime import datetime, timedelta
        from importlib.metadata import version

        from llm_benchmark.monitor import diagnose_bottleneck, summarize_system_samples
        from ocr_benchmark.report import build_model_result_payload, save_leaderboard_and_report
        from ocr_benchmark.table_parser import compute_teds_score, extract_tables_and_segments

        # 1. Symmetry: equivalent 4x3 tables where 1 row overflows to 4 cols
        html_overflow = (
            "<table>"
            "<tr><th>A</th><th>B</th><th>C</th></tr>"
            "<tr><td>1</td><td>2</td><td>3</td></tr>"
            "<tr><td>4</td><td>5</td><td>6</td><td>EXTRA</td></tr>"
            "<tr><td>7</td><td>8</td><td>9</td></tr>"
            "</table>"
        )
        latex_overflow = (
            r"\begin{tabular}{|c|c|c|}"
            "\nA & B & C \\\\\n"
            "1 & 2 & 3 \\\\\n"
            "4 & 5 & 6 & EXTRA \\\\\n"
            "7 & 8 & 9 \\\\\n"
            r"\end{tabular}"
        )
        for sample in (html_overflow, latex_overflow):
            _, tbls = extract_tables_and_segments(sample)
            self.assertEqual(len(tbls), 1)
            t = tbls[0]
            self.assertTrue(t.parse_valid)
            self.assertFalse(t.render_valid)
            self.assertFalse(t.grid_strict_valid)
            self.assertTrue(t.has_row_overflow)
            self.assertEqual(t.target_cols, 3)
            self.assertAlmostEqual(t.row_consistency, 0.75, places=5)

        # 2. Symmetry: equivalent 4x3 tables where 1 row underflows to 2 cols
        html_underflow = (
            "<table>"
            "<tr><th>A</th><th>B</th><th>C</th></tr>"
            "<tr><td>1</td><td>2</td><td>3</td></tr>"
            "<tr><td>4</td><td>5</td></tr>"
            "<tr><td>7</td><td>8</td><td>9</td></tr>"
            "</table>"
        )
        latex_underflow = (
            r"\begin{tabular}{|c|c|c|}"
            "\nA & B & C \\\\\n"
            "1 & 2 & 3 \\\\\n"
            "4 & 5 \\\\\n"
            "7 & 8 & 9 \\\\\n"
            r"\end{tabular}"
        )
        for sample in (html_underflow, latex_underflow):
            _, tbls = extract_tables_and_segments(sample)
            self.assertEqual(len(tbls), 1)
            t = tbls[0]
            self.assertTrue(t.parse_valid)
            self.assertTrue(t.render_valid)
            self.assertFalse(t.grid_strict_valid)
            self.assertFalse(t.has_row_overflow)
            self.assertTrue(t.has_row_underflow)
            self.assertEqual(t.target_cols, 3)
            self.assertAlmostEqual(t.row_consistency, 0.75, places=5)

        # 3. HTML <colgroup> declared_cols & rowspan overflow detection
        html_colgroup_ov = (
            "<table><colgroup><col span=\"2\"></colgroup>"
            "<tr><td>A</td><td>B</td><td>C</td></tr>"
            "<tr><td>1</td><td>2</td></tr>"
            "</table>"
        )
        _, cg_tbls = extract_tables_and_segments(html_colgroup_ov)
        self.assertEqual(cg_tbls[0].declared_cols, 2)
        self.assertFalse(cg_tbls[0].render_valid)
        self.assertTrue(cg_tbls[0].has_row_overflow)

        html_rowspan_ov = (
            "<table>"
            "<tr><td rowspan=\"2\">L</td><td>R1</td></tr>"
            "<tr><td>A</td><td>B</td></tr>"
            "</table>"
        )
        _, rs_tbls = extract_tables_and_segments(html_rowspan_ov)
        self.assertEqual(rs_tbls[0].target_cols, 2)
        self.assertFalse(rs_tbls[0].render_valid)
        self.assertTrue(rs_tbls[0].has_row_overflow)

        # 4. Unclosed HTML & LaTeX tables
        for broken in ("<table><tr><td>ก</td><td>ข</td></tr>", r"\begin{tabular}{cc} ก & ข \\"):
            _, br_tbls = extract_tables_and_segments(broken)
            self.assertEqual(len(br_tbls), 1)
            self.assertFalse(br_tbls[0].parse_valid)
            self.assertFalse(br_tbls[0].render_valid)
            self.assertFalse(br_tbls[0].grid_strict_valid)
            self.assertAlmostEqual(br_tbls[0].row_consistency, 0.0, places=5)

        # 5. Un-normalized TEDS invariant (raw rows are not padded before TEDS)
        gt_2x2 = "<table><tr><td>A</td><td>B</td></tr><tr><td>1</td><td>2</td></tr></table>"
        jagged_2x2 = "<table><tr><td>A</td><td>B</td></tr><tr><td>1</td></tr></table>"
        _, gt_t = extract_tables_and_segments(gt_2x2)
        _, jag_t = extract_tables_and_segments(jagged_2x2)
        teds_raw, teds_s_raw = compute_teds_score(gt_t, jag_t)
        self.assertLess(teds_raw, 1.0)
        self.assertLess(teds_s_raw, 1.0)
        self.assertEqual(len(jag_t[0].rows[1]), 1)

        # 6. End-to-end evaluate_page + aggregate + report
        pm_ov, _, _, _ = evaluate_page("doc_ov", "tbl", gt_2x2, html_overflow, 25.0, gt_table_raw=gt_2x2)
        pm_un, _, _, _ = evaluate_page("doc_un", "tbl", gt_2x2, latex_underflow, 25.0, gt_table_raw=gt_2x2)
        self.assertEqual(pm_ov.pred_table_overflow_count, 1)
        self.assertAlmostEqual(float(pm_ov.pred_table_render_rate or 0.0), 0.0, places=5)
        self.assertAlmostEqual(float(pm_un.pred_table_render_rate or 0.0), 1.0, places=5)
        self.assertAlmostEqual(float(pm_un.pred_table_grid_strict_rate or 0.0), 0.0, places=5)

        pm_text, _, _, _ = evaluate_page("doc_text", "tbl", gt_2x2, "A B 1 2", 25.0, gt_table_raw=gt_2x2)
        agg = aggregate_model_metrics([pm_ov, pm_un, pm_text], total_inference_s=1.0)
        self.assertAlmostEqual(float(agg.table_parse_pct or 0.0), 100.0, places=1)
        self.assertAlmostEqual(float(agg.table_render_pct or 0.0), 50.0, places=1)
        self.assertAlmostEqual(float(agg.table_grid_strict_pct or 0.0), 0.0, places=1)
        self.assertAlmostEqual(float(agg.table_row_consistency_pct or 0.0), 75.0, places=1)
        self.assertEqual(agg.table_overflow_count, 1)
        text_agg = aggregate_model_metrics([pm_text], total_inference_s=1.0)
        self.assertIsNone(text_agg.table_parse_pct)
        self.assertIsNone(text_agg.table_render_pct)
        self.assertIsNone(text_agg.table_grid_strict_pct)
        self.assertIsNone(text_agg.table_row_consistency_pct)
        self.assertEqual(text_agg.avg_teds, 0.0)
        legacy_page = replace(pm_un, pred_table_render_rate=None)
        self.assertIsNone(aggregate_model_metrics([pm_ov, legacy_page], total_inference_s=1.0).table_render_pct)

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_grid"
            sys_sum = summarize_system_samples([])
            bneck = diagnose_bottleneck(sys_sum)
            m_spec = OCRModelSpec(name="test-grid", display_name="Test Grid", engine_type="mock")
            text_spec = OCRModelSpec(name="tesseract5-tha", display_name="Tesseract 5", engine_type="tesseract")
            written = save_leaderboard_and_report(
                run_dir=run_dir,
                run_id="run_grid",
                bench_config=OCRBenchmarkConfig(),
                manifest={"dataset_id": "ds", "sample_size": 3, "total_human_verified_found": 3},
                model_results=[
                    build_model_result_payload(m_spec, agg, sys_sum, bneck, {}, run_dir, run_dir),
                    build_model_result_payload(text_spec, text_agg, sys_sum, bneck, {}, run_dir, run_dir),
                ],
            )
            rep_md = written["report_md"].read_text(encoding="utf-8")
            self.assertNotIn("| Parse% |", rep_md)
            self.assertIn("Render%", rep_md)
            self.assertIn("Grid-strict%", rep_md)
            self.assertIn("RowCons (%)", rep_md)
            self.assertIn("| 0 / 0 | - | - | - | - |", rep_md)
            leaderboard = json.loads(written["leaderboard_json"].read_text(encoding="utf-8"))
            from importlib.metadata import version

            metadata = leaderboard["metadata"]
            self.assertEqual(metadata["pythainlp_version"], version("pythainlp"))
            self.assertEqual(metadata["rapidfuzz_version"], version("rapidfuzz"))
            self.assertEqual(metadata["generated_at_utc"], leaderboard["generated_at_utc"])
            self.assertEqual(datetime.fromisoformat(metadata["generated_at_utc"]).utcoffset(), timedelta(0))

    def test_empty_latex_table_fails_grid_validation(self) -> None:
        from ocr_benchmark.table_parser import parse_latex_tabular

        empty_table = r"\begin{tabular}{cc} \hline \end{tabular}"
        table = parse_latex_tabular(empty_table)
        self.assertEqual(table.rows, [])
        self.assertEqual(table.declared_cols, 2)
        self.assertIn("empty_table", table.validation_notes)
        self.assertFalse(table.parse_valid)
        self.assertFalse(table.render_valid)
        self.assertFalse(table.grid_strict_valid)
        self.assertEqual(table.row_consistency, 0.0)

        page, _, _, _ = evaluate_page("empty_table", "tbl", "", empty_table, 25.0)
        self.assertEqual(page.pred_table_count, 1)
        self.assertEqual(page.pred_table_parse_rate, 0.0)
        self.assertEqual(page.pred_table_render_rate, 0.0)

    def test_latex_colspec_variants_and_multirow_no_double_count(self) -> None:
        from ocr_benchmark.table_parser import compute_teds_score, extract_tables_and_segments

        # 1. Group A preserved: genuine header overflow
        group_a_latex = (
            r"\begin{tabular}{|c|c|c|}" "\n"
            r"\hline" "\n"
            r"หัวข้อ & ยอดเดิม & ยอดใหม่ & เกินมา \\" "\n"
            r"\hline" "\n"
            r"ก & 1 & 2 \\" "\n"
            r"ข & 3 & 4 \\" "\n"
            r"ค & 5 & 6 \\" "\n"
            r"\hline" "\n"
            r"\end{tabular}"
        )
        _, tbls_a = extract_tables_and_segments(group_a_latex)
        self.assertEqual(len(tbls_a), 1)
        self.assertFalse(tbls_a[0].render_valid)
        self.assertTrue(tbls_a[0].has_row_overflow)
        self.assertEqual(tbls_a[0].overflow_rows, [0])

        # 2a. Group B: unbraced * repeat specs
        unbraced_star_5 = (
            r"\begin{tabular}{|l|*{4}r|}" "\n"
            r"รายการ & ก & ข & ค & ง \\" "\n"
            r"1 & 10 & 20 & 30 & 40 \\" "\n"
            r"\end{tabular}"
        )
        _, tbls_s5 = extract_tables_and_segments(unbraced_star_5)
        self.assertEqual(tbls_s5[0].declared_cols, 5)
        self.assertTrue(tbls_s5[0].render_valid)
        self.assertTrue(tbls_s5[0].grid_strict_valid)
        self.assertFalse(tbls_s5[0].has_row_overflow)

        unbraced_star_3 = (
            r"\begin{tabular}{*3c}" "\n"
            r"A & B & C \\" "\n"
            r"1 & 2 & 3 \\" "\n"
            r"\end{tabular}"
        )
        _, tbls_s3 = extract_tables_and_segments(unbraced_star_3)
        self.assertEqual(tbls_s3[0].declared_cols, 3)
        self.assertTrue(tbls_s3[0].render_valid)
        self.assertTrue(tbls_s3[0].grid_strict_valid)
        self.assertFalse(tbls_s3[0].has_row_overflow)

        # 2b. Group B: tabular* [t] after width, \extracolsep{\fill}, \vline, D{...}, custom C/x col letters
        tabular_star_latex = (
            r"\begin{tabular*}{\textwidth}[t]{@{\extracolsep{\fill}} \vline l D{.}{.}{2} C{3cm} x{2cm} \vline}" "\n"
            r"รายการ & จำนวน & หน่วย & หมายเหตุ \\" "\n"
            r"งบดำเนินงาน & 10.50 & บาท & ปกติ \\" "\n"
            r"\end{tabular*}"
        )
        _, tbls_ts = extract_tables_and_segments(tabular_star_latex)
        self.assertEqual(tbls_ts[0].declared_cols, 4)
        self.assertTrue(tbls_ts[0].render_valid)
        self.assertTrue(tbls_ts[0].grid_strict_valid)

        # 2c. Group B: \\& without whitespace and nested inner tabular
        nested_and_tight_latex = (
            r"\begin{tabular}{|c|l|l|}" "\n"
            r"ที่ & หัวข้อ & รายละเอียด \\" "\n"
            r"\multirow{2}{*}{1} & ข้อ 1 & \begin{tabular}[c]{@{}l@{}} บรรทัด 1 \\ บรรทัด 2 \end{tabular}\\& ข้อ 2 & ปิดท้าย \\" "\n"
            r"\end{tabular}"
        )
        _, tbls_nt = extract_tables_and_segments(nested_and_tight_latex)
        self.assertEqual(len(tbls_nt), 1)
        self.assertTrue(tbls_nt[0].render_valid)
        self.assertTrue(tbls_nt[0].grid_strict_valid)
        self.assertEqual(len(tbls_nt[0].rows), 3)
        self.assertEqual(tbls_nt[0].rows[1][2].text, "บรรทัด 1 บรรทัด 2")
        self.assertEqual(tbls_nt[0].rows[2][0].text, "ข้อ 2")
        self.assertEqual(tbls_nt[0].rows[2][1].text, "ปิดท้าย")

        # 2d. Group B: genuine VLM colspec mismatch adds diagnostic note
        vlm_mismatch = (
            r"\begin{tabular}{|c|c|}" "\n"
            r"A & B & C \\" "\n"
            r"1 & 2 & 3 \\" "\n"
            r"4 & 5 & 6 \\" "\n"
            r"7 & 8 & 9 \\" "\n"
            r"10 & 11 & 12 \\" "\n"
            r"\end{tabular}"
        )
        _, tbls_mm = extract_tables_and_segments(vlm_mismatch)
        self.assertFalse(tbls_mm[0].render_valid)
        self.assertTrue(tbls_mm[0].has_row_overflow)
        self.assertIn("colspec_mismatch:declared=2,modal=3", tbls_mm[0].validation_notes)

        # 3a. Group C: \multirow{3} with \cline{2-4} and empty unspanned "หมายเหตุ" column
        cline_multirow = (
            r"\begin{tabular}{|l|l|r|l|}" "\n"
            r"\hline" "\n"
            r"หมวด & รายการ & จำนวน & หมายเหตุ \\" "\n"
            r"\hline" "\n"
            r"\multirow{3}{*}{หมวด ก} & ย่อย 1 & 10 & \\" "\n"
            r"\cline{2-4}" "\n"
            r" & ย่อย 2 & 20 & \\" "\n"
            r"\cline{2-4}" "\n"
            r" & ย่อย 3 & 30 & ครบ \\" "\n"
            r"\hline" "\n"
            r"\end{tabular}"
        )
        _, tbls_cm = extract_tables_and_segments(cline_multirow)
        self.assertEqual(len(tbls_cm), 1)
        t_cm = tbls_cm[0]
        self.assertTrue(t_cm.render_valid)
        self.assertTrue(t_cm.grid_strict_valid)
        self.assertFalse(t_cm.has_row_overflow)
        self.assertFalse(t_cm.has_dangling_rowspan)
        self.assertEqual(t_cm.rows[1][0].rowspan, 1 + 2)  # rowspan == 3

        # 3b. Group C: line-height \multirow{k} next to \makecell (clamps to rowspan=1, matches flat 6x3 HTML)
        line_height_latex = (
            r"\begin{tabular}{|c|l|c|}" "\n"
            r"\hline" "\n"
            r"ลำดับ & รายการ & ค่า \\" "\n"
            r"\hline" "\n"
            r"\multirow{3}{*}{1} & \makecell{ก \\ ข \\ ค} & 10 \\" "\n"
            r"\multirow{3}{*}{2} & \makecell{ง \\ จ \\ ฉ} & 20 \\" "\n"
            r"\multirow{3}{*}{3} & \makecell{ช \\ ซ \\ ฌ} & 30 \\" "\n"
            r"\multirow{4}{*}{4} & \makecell{ญ \\ ฎ \\ ฏ \\ ฐ} & 40 \\" "\n"
            r"\multirow{3}{*}{5} & \makecell{ฑ \\ ฒ \\ ณ} & 50 \\" "\n"
            r"\hline" "\n"
            r"\end{tabular}"
        )
        html_6x3 = (
            "<table>"
            "<tr><th>ลำดับ</th><th>รายการ</th><th>ค่า</th></tr>"
            "<tr><td>1</td><td>ก<br>ข<br>ค</td><td>10</td></tr>"
            "<tr><td>2</td><td>ง<br>จ<br>ฉ</td><td>20</td></tr>"
            "<tr><td>3</td><td>ช<br>ซ<br>ฌ</td><td>30</td></tr>"
            "<tr><td>4</td><td>ญ<br>ฎ<br>ฏ<br>ฐ</td><td>40</td></tr>"
            "<tr><td>5</td><td>ฑ<br>ฒ<br>ณ</td><td>50</td></tr>"
            "</table>"
        )
        _, tbls_lh = extract_tables_and_segments(line_height_latex)
        _, tbls_html6 = extract_tables_and_segments(html_6x3)
        t_lh = tbls_lh[0]
        self.assertTrue(t_lh.render_valid)
        self.assertTrue(t_lh.grid_strict_valid)
        self.assertEqual(t_lh.overflow_rows, [])
        self.assertFalse(t_lh.has_dangling_rowspan)
        teds_lh, teds_s_lh = compute_teds_score(tbls_html6, tbls_lh)
        self.assertAlmostEqual(teds_lh, 1.0, places=5)
        self.assertAlmostEqual(teds_s_lh, 1.0, places=5)

        # 3c. Group C: all-\multirow{2} header row followed by `& & \\ \hline`
        all_mr_header = (
            r"\begin{tabular}{|c|c|c|}" "\n"
            r"\hline" "\n"
            r"\multirow{2}{*}{ที่} & \multirow{2}{*}{รายการ} & \multirow{2}{*}{จำนวน} \\" "\n"
            r"& & \\" "\n"
            r"\hline" "\n"
            r"1 & ก & 100 \\" "\n"
            r"\hline" "\n"
            r"\end{tabular}"
        )
        _, tbls_am = extract_tables_and_segments(all_mr_header)
        self.assertTrue(tbls_am[0].render_valid)
        self.assertTrue(tbls_am[0].grid_strict_valid)
        self.assertFalse(tbls_am[0].has_row_overflow)

        # 3d. Group C: nil row `- & - & - \\` preserved cleanly
        nil_row_latex = (
            r"\begin{tabular}{|c|c|c|}" "\n"
            r"ที่ & รายการ & จำนวน \\" "\n"
            r"- & - & - \\" "\n"
            r"1 & ก & 10 \\" "\n"
            r"\end{tabular}"
        )
        _, tbls_nil = extract_tables_and_segments(nil_row_latex)
        self.assertTrue(tbls_nil[0].render_valid)
        self.assertTrue(tbls_nil[0].grid_strict_valid)
        self.assertEqual(len(tbls_nil[0].rows), 3)


class TestMultiMachineDecoupling(unittest.TestCase):
    def test_discrete_vs_unified_memory_clamping_and_preflight(self) -> None:
        from ocr_benchmark.hardware import HardwareInfo, resolve_hardware_profile_name
        from ocr_benchmark.lifecycle import _clamp_vllm_args_to_available_memory
        from ocr_benchmark.preflight import run_preflight_checks

        discrete_a2000 = HardwareInfo(
            hostname="tensor-node01",
            arch="amd64",
            os_name="Linux",
            gpu_detected=True,
            gpu_name="NVIDIA RTX A2000 12GB",
            gpu_count=1,
            driver_version="610.57.04",
            memory_mode="discrete",
            gpu_mem_total_gb=12.0,
            gpu_mem_free_gb=11.95,
            gpu_mem_avail_ratio=11.95 / 12.0,
            sys_ram_total_gb=64.0,
            sys_ram_avail_gb=12.0,
        )
        # Host RAM is 81% busy, but GPU VRAM is 99.6% free -> must NOT clamp 0.80
        clamped = _clamp_vllm_args_to_available_memory(
            ["--gpu-memory-utilization", "0.80"],
            hw_info=discrete_a2000,
        )
        self.assertEqual(clamped[1], "0.80")
        self.assertEqual(resolve_hardware_profile_name("auto", discrete_a2000), "a2000-12gb")

        unified_gb10 = HardwareInfo(
            hostname="megacube",
            arch="arm64",
            os_name="Linux",
            gpu_detected=True,
            gpu_name="NVIDIA GB10",
            gpu_count=1,
            driver_version="580.95.05",
            memory_mode="unified",
            gpu_mem_total_gb=120.0,
            gpu_mem_free_gb=60.0,
            gpu_mem_avail_ratio=0.50,
            sys_ram_total_gb=120.0,
            sys_ram_avail_gb=60.0,
        )
        self.assertEqual(resolve_hardware_profile_name("auto", unified_gb10), "dgx-spark")
        unified_clamped = _clamp_vllm_args_to_available_memory(
            ["--gpu-memory-utilization", "0.85"],
            avail_ratio=0.50,
            hw_info=unified_gb10,
        )
        self.assertEqual(unified_clamped[1], "0.45")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bench_cfg = OCRBenchmarkConfig(data_dir=str(tmp_path / "data"), output_dir=str(tmp_path / "out"))
            small_md = OCRModelSpec(
                name="openthai-ocr-md-2.2",
                display_name="OpenThai MD 2.2",
                engine_type="openthai_md",
                hf_repo_id="iapp/OpenThai2.2-OCR-Markdown-20261127",
                revision="v2.2.2",
                container_group="vllm-spark",
            )
            big_vlm = OCRModelSpec(
                name="qwen36-35b-a3b-vlm",
                display_name="Qwen 3.6",
                engine_type="vllm_vision",
                hf_repo_id="Qwen/Qwen3.6-35B-A3B",
                container_group="vllm-spark",
                engine_options={"min_free_mem_gb_for_bf16": 76},
            )
            valid_probe = {
                "ok": True,
                "cuda_available": True,
                "device_count": 1,
                "vllm_version": "0.32.0",
                "transformers_version": "5.19.0",
                "huggingface_hub_version": "1.25.0",
                "detail": "CUDA OK",
            }
            with (
                patch("ocr_benchmark.preflight._probe_vllm_docker_cuda", return_value=valid_probe),
                patch("ocr_benchmark.preflight._probe_hf_repo", return_value=(True, "HTTP 200")),
            ):
                rep = run_preflight_checks(
                    bench_cfg,
                    [small_md, big_vlm],
                    use_docker=True,
                    hw_info=discrete_a2000,
                )
                self.assertFalse(rep["ok"])
                self.assertTrue(rep["models"][0]["ok"])
                self.assertFalse(rep["models"][1]["ok"])
                self.assertIn("GPU VRAM Free", rep["models"][1]["notes"][0])

    def test_hardware_profile_overlay_and_instance_tag(self) -> None:
        from ocr_benchmark.config import apply_hardware_profile, apply_instance_tag

        _, models = load_ocr_config("configs/ocr_models.yaml")
        overlaid = apply_hardware_profile(models, "a2000-12gb", "configs/hardware_profiles.yaml")
        tagged = apply_instance_tag({"openthai-ocr-md-2.2": overlaid["openthai-ocr-md-2.2"]}, "a2000")
        self.assertIn("openthai-ocr-md-2.2@a2000", tagged)
        spec = tagged["openthai-ocr-md-2.2@a2000"]
        self.assertEqual(spec.base_model_name, "openthai-ocr-md-2.2")
        self.assertEqual(spec.hardware_profile, "a2000-12gb")
        self.assertEqual(spec.concurrency, 4)
        self.assertEqual(spec.max_tokens, 4096)
        args = spec.vllm_serve_args
        self.assertEqual(args[args.index("--gpu-memory-utilization") + 1], "0.80")
        self.assertEqual(args[args.index("--max-model-len") + 1], "8192")
        self.assertEqual(args[args.index("--max-num-seqs") + 1], "4")
        self.assertEqual(args[args.index("--served-model-name") + 1], "openthai-ocr-md-2.2@a2000")
        self.assertIn("--enforce-eager", args)

    def test_portable_paths_across_docker_linux_and_windows(self) -> None:
        from ocr_benchmark.dataset import resolve_dataset_image_path
        from ocr_benchmark.ui.server import BenchmarkUIController

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cache_dir = tmp_path / "data" / "dataset_6"
            img_dir = cache_dir / "images"
            img_dir.mkdir(parents=True, exist_ok=True)
            img_file = img_dir / "000__form__doc1.png"
            img_file.write_bytes(b"\x89PNG\r\n\x1a\n")

            resolved = resolve_dataset_image_path("/workspace/ocr_benchmark_data/dataset_6/images/000__form__doc1.png", cache_dir)
            self.assertEqual(resolved.resolve(), img_file.resolve())

            out_dir = tmp_path / "out"
            diff_file = out_dir / "run_x" / "diff_images" / "m" / "all_pages" / "p.png"
            diff_file.parent.mkdir(parents=True, exist_ok=True)
            diff_file.write_bytes(b"\x89PNG\r\n\x1a\n")

            ctrl = BenchmarkUIController(
                bench_config=OCRBenchmarkConfig(data_dir=str(tmp_path / "data"), output_dir=str(out_dir)),
                models={},
            )
            url = ctrl._to_media_url("/home/naravit/tensor_benchmark/ocr_benchmark_outputs/run_x/diff_images/m/all_pages/p.png")
            self.assertEqual(url, "/api/media/out/run_x/diff_images/m/all_pages/p.png")

    def test_cross_machine_export_and_merge_runs(self) -> None:
        from ocr_benchmark.hardware import HardwareInfo
        from ocr_benchmark.merge import export_run_bundle, merge_runs
        from ocr_benchmark.runner import run_ocr_suite
        from ocr_benchmark.ui.server import BenchmarkUIController

        hw_dgx = HardwareInfo(
            hostname="megacube",
            arch="arm64",
            os_name="Linux",
            gpu_detected=True,
            gpu_name="NVIDIA GB10",
            gpu_count=1,
            driver_version="580.95.05",
            memory_mode="unified",
            gpu_mem_total_gb=120.0,
            gpu_mem_free_gb=80.0,
            gpu_mem_avail_ratio=0.67,
            sys_ram_total_gb=120.0,
            sys_ram_avail_gb=80.0,
        )
        hw_a2000 = HardwareInfo(
            hostname="tensor-node01",
            arch="amd64",
            os_name="Linux",
            gpu_detected=True,
            gpu_name="NVIDIA RTX A2000 12GB",
            gpu_count=1,
            driver_version="610.57.04",
            memory_mode="discrete",
            gpu_mem_total_gb=12.0,
            gpu_mem_free_gb=11.9,
            gpu_mem_avail_ratio=0.99,
            sys_ram_total_gb=64.0,
            sys_ram_avail_gb=48.0,
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg_a = OCRBenchmarkConfig(
                sample_size=4,
                warmup_pages=0,
                checkpoint_every_n=2,
                data_dir=str(tmp_path / "data_a"),
                output_dir=str(tmp_path / "out_a"),
                save_diff_images=True,
                worst_k_images=2,
            )
            cfg_b = OCRBenchmarkConfig(
                sample_size=4,
                warmup_pages=0,
                checkpoint_every_n=2,
                data_dir=str(tmp_path / "data_b"),
                output_dir=str(tmp_path / "out_b"),
                save_diff_images=True,
                worst_k_images=2,
            )
            m_a = OCRModelSpec(name="tesseract5-tha", display_name="Tesseract", engine_type="mock", concurrency=1)
            m_b = OCRModelSpec(
                name="openthai-ocr-md-2.2@a2000",
                display_name="OpenThai MD 2.2 [@a2000]",
                engine_type="mock",
                base_model_name="openthai-ocr-md-2.2",
                hardware_profile="a2000-12gb",
                instance_tag="a2000",
                concurrency=1,
            )

            with patch("ocr_benchmark.runner.detect_hardware_info", return_value=hw_dgx):
                res_a = asyncio.run(
                    run_ocr_suite(cfg_a, [m_a], run_id="run_dgx", backend_override="mock", use_docker=False, limit=4)
                )
            with patch("ocr_benchmark.runner.detect_hardware_info", return_value=hw_a2000):
                res_b = asyncio.run(
                    run_ocr_suite(cfg_b, [m_b], run_id="run_a2000", backend_override="mock", use_docker=False, limit=4)
                )

            bundle_tar = tmp_path / "bundles" / "a2000_bundle.tar.gz"
            export_info = export_run_bundle(Path(res_b["run_dir"]), bundle_tar, model_names=["openthai-ocr-md-2.2@a2000"])
            self.assertTrue(bundle_tar.exists())
            self.assertEqual(export_info["models_exported"], ["openthai-ocr-md-2_2_a2000"])

            merged_dir = tmp_path / "out_merged" / "run_combined"
            merged = merge_runs(
                [Path(res_a["run_dir"]), bundle_tar],
                merged_dir,
                OCRBenchmarkConfig(data_dir=str(tmp_path / "data_a"), output_dir=str(tmp_path / "out_merged")),
            )
            self.assertTrue(merged["mixed_hardware"])
            self.assertEqual(merged["distinct_gpus"], ["NVIDIA GB10", "NVIDIA RTX A2000 12GB"])
            self.assertEqual(set(merged["models_merged"]), {"tesseract5-tha", "openthai-ocr-md-2.2@a2000"})

            rep_md = Path(merged["written"]["report_md"]).read_text(encoding="utf-8")
            self.assertIn("[!WARNING]", rep_md)
            self.assertIn("GPU / Host", rep_md)
            self.assertIn("RTX A2000 12GB @tensor-node01", rep_md)

            ctrl = BenchmarkUIController(
                bench_config=OCRBenchmarkConfig(data_dir=str(tmp_path / "data_a"), output_dir=str(tmp_path / "out_merged")),
                models={"tesseract5-tha": m_a},
                initial_run_id="run_combined",
            )
            pages = ctrl.get_pages(run_id="run_combined", model_name="openthai-ocr-md-2.2@a2000")
            self.assertEqual(len(pages["pages"]), 4)
            self.assertTrue(pages["pages"][0]["diff_image_url"].startswith("/api/media/out/"))
            diff = ctrl.get_page_diff(pages["pages"][0]["doc_id"], run_id="run_combined", model_name="openthai-ocr-md-2.2@a2000")
            self.assertIsNotNone(diff)
            self.assertTrue(diff["diff_image_url"].startswith("/api/media/out/"))

            merged_predictions = next((merged_dir / "models" / "openthai-ocr-md-2_2_a2000").glob("predictions.jsonl"))
            sample = json.loads(merged_predictions.read_text().splitlines()[0])
            html = Path(sample["diff_html_path"])
            self.assertTrue(html.is_relative_to(merged_dir))
            self.assertTrue(html.is_file())
            self.assertTrue(Path(sample["annotated_image_path"]).is_file())

            from shutil import copytree
            different_gt = tmp_path / "different_gt"
            copytree(Path(res_b["run_dir"]), different_gt)
            reference_path = different_gt / "sample_manifest_100.json"
            original_manifest = json.loads(reference_path.read_text())
            for field in ("ground_truth", "ground_truth_table"):
                altered = json.loads(json.dumps(original_manifest))
                altered["samples"][0][field] += "changed"
                reference_path.write_text(json.dumps(altered))
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Manifest mismatch"):
                    merge_runs([Path(res_a["run_dir"]), different_gt], tmp_path / field, cfg_a)

            reference_path.write_text(json.dumps(original_manifest))
            prediction_path = next(different_gt.glob("models/*/predictions.jsonl"))
            original_predictions = prediction_path.read_text()
            records = [json.loads(line) for line in original_predictions.splitlines()]
            records[0]["ground_truth"] += "old worker override"
            prediction_path.write_text("\n".join(map(json.dumps, records)))
            with self.assertRaisesRegex(ValueError, "Saved reference mismatch"):
                merge_runs([Path(res_a["run_dir"]), different_gt], tmp_path / "stale_manifest", cfg_a)
            prediction_path.write_text(original_predictions)

            # A report built on a different host keeps the evaluation versions from the sources.
            old_leaderboard_path = different_gt / "leaderboard.json"
            old_leaderboard = json.loads(old_leaderboard_path.read_text())
            old_leaderboard["models"][0]["evaluation_metadata"]["rapidfuzz_version"] = "other-version"
            old_leaderboard_path.write_text(json.dumps(old_leaderboard))
            reference_path.write_text(json.dumps(original_manifest))
            mixed = merge_runs([Path(res_a["run_dir"]), different_gt], tmp_path / "versions", cfg_a)
            metadata = json.loads(Path(mixed["written"]["leaderboard_json"]).read_text())
            self.assertIsNone(metadata["metadata"]["rapidfuzz_version"])
            self.assertIn("other-version", {m["evaluation_metadata"]["rapidfuzz_version"] for m in metadata["models"]})

            # Manifest mismatch must fail unless allow_partial_manifest=True
            cfg_mismatch = OCRBenchmarkConfig(
                sample_size=2,
                sample_seed=99,
                warmup_pages=0,
                data_dir=str(tmp_path / "data_c"),
                output_dir=str(tmp_path / "out_c"),
                save_diff_images=False,
            )
            with patch("ocr_benchmark.runner.detect_hardware_info", return_value=hw_a2000):
                res_c = asyncio.run(
                    run_ocr_suite(cfg_mismatch, [m_b], run_id="run_c", backend_override="mock", use_docker=False, limit=2)
                )
            with self.assertRaises(ValueError):
                merge_runs([Path(res_a["run_dir"]), Path(res_c["run_dir"])], tmp_path / "out_fail" / "run_bad", cfg_a)

    def test_tagged_cli_reevaluation_preserves_speed_and_hardware(self) -> None:
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO
        from run_ocr_benchmark import main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = [
                "--config", "configs/ocr_models_a2000.json",
                "--data-dir", str(root / "data"), "--output-dir", str(root / "runs"),
                "--run-id", "tagged", "--models", "openthai-ocr-md-2.2",
                "--instance-tag", "a2000",
            ]
            with redirect_stdout(StringIO()):
                self.assertEqual(main(args + ["--backend", "mock", "--limit", "2",
                                              "--speed-mode", "both"]), 0)
            leaderboard = root / "runs" / "tagged" / "leaderboard.json"
            before = json.loads(leaderboard.read_text())["models"][0]
            output = StringIO()
            with redirect_stdout(output):
                self.assertEqual(main(args + ["--re-evaluate"]), 0)
            self.assertIn("[Re-eval] Processing openthai-ocr-md-2.2@a2000", output.getvalue())
            after = json.loads(leaderboard.read_text())["models"][0]
            self.assertEqual(before["model"], after["model"])
            self.assertTrue(before["hardware"])
            self.assertEqual(before["hardware"], after["hardware"])
            for key in ("speed_mode", "effective_concurrency", "latency_p95_ms", "throughput_pages_per_sec"):
                self.assertEqual(before["metrics"][key], after["metrics"][key])
            self.assertEqual(after["metrics"]["speed_mode"], "both")
            self.assertIsNotNone(after["metrics"]["throughput_pages_per_sec"])
            self.assertGreater(after["evaluation_metadata"]["evaluated_at_utc"],
                               before["evaluation_metadata"]["evaluated_at_utc"])

            snapshot = leaderboard.read_bytes()
            error = StringIO()
            wrong_tag = args[:-1] + ["missing", "--re-evaluate"]
            with redirect_stderr(error):
                self.assertEqual(main(wrong_tag), 2)
            self.assertIn("no saved predictions", error.getvalue())
            self.assertEqual(leaderboard.read_bytes(), snapshot)

    def test_resume_rejects_changed_manifest_and_speed_before_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = OCRBenchmarkConfig(sample_size=2, warmup_pages=0, save_diff_images=False,
                                     data_dir=str(root / "data"), output_dir=str(root / "runs"))
            spec = OCRModelSpec(name="mock", display_name="Mock", engine_type="mock")
            kwargs = dict(bench_config=cfg, models=[spec], run_id="resume",
                          backend_override="mock", use_docker=False)
            asyncio.run(run_ocr_suite(**kwargs, limit=2, speed_mode="configured"))
            run_dir = root / "runs" / "resume"
            files = [run_dir / "sample_manifest_100.json", run_dir / "leaderboard.json",
                     run_dir / "models" / "mock" / "predictions.jsonl"]
            before = [path.read_bytes() for path in files]
            with self.assertRaisesRegex(ValueError, "different sample manifest"):
                asyncio.run(run_ocr_suite(**kwargs, limit=1, speed_mode="configured"))
            with self.assertRaisesRegex(ValueError, "different benchmark settings"):
                asyncio.run(run_ocr_suite(**kwargs, limit=2, speed_mode="both"))
            self.assertEqual([path.read_bytes() for path in files], before)
            with patch("ocr_benchmark.runner.run_single_model") as run_model:
                resumed = asyncio.run(run_ocr_suite(**kwargs, limit=2, speed_mode="configured"))
                run_model.assert_not_called()
            self.assertEqual(resumed["models_completed"], 1)

    def test_speed_mode_latency_and_separate_throughput(self) -> None:
        from ocr_benchmark.runner import run_ocr_suite

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = OCRBenchmarkConfig(
                sample_size=4,
                warmup_pages=0,
                checkpoint_every_n=2,
                data_dir=str(tmp_path / "data"),
                output_dir=str(tmp_path / "out"),
                save_diff_images=False,
            )
            spec = OCRModelSpec(
                name="openthai-ocr-md-2.2",
                display_name="OpenThai MD 2.2",
                engine_type="mock",
                concurrency=8,
            )

            res_lat = asyncio.run(
                run_ocr_suite(
                    cfg,
                    [spec],
                    run_id="run_lat",
                    backend_override="mock",
                    use_docker=False,
                    limit=4,
                    speed_mode="latency",
                )
            )
            m_lat = res_lat["results"][0]["metrics"]
            self.assertEqual(m_lat["speed_mode"], "latency")
            self.assertEqual(m_lat["effective_concurrency"], 1)
            self.assertIsNone(m_lat["throughput_pages_per_sec"])

            res_both = asyncio.run(
                run_ocr_suite(
                    cfg,
                    [spec],
                    run_id="run_both",
                    backend_override="mock",
                    use_docker=False,
                    limit=4,
                    speed_mode="both",
                    throughput_pages=4,
                )
            )
            m_both = res_both["results"][0]["metrics"]
            self.assertEqual(m_both["speed_mode"], "both")
            self.assertEqual(m_both["effective_concurrency"], 1)
            self.assertEqual(m_both["throughput_concurrency"], 8)
            self.assertEqual(m_both["throughput_pages"], 4)
            self.assertGreater(m_both["throughput_pages_per_sec"], 0.0)
            rep_md = Path(res_both["written"]["report_md"]).read_text(encoding="utf-8")
            self.assertIn("c=1 + c=8 (max)", rep_md)
            self.assertIn("Pages/sec", rep_md)


class TestModelDecoupledFairEvaluation(unittest.TestCase):
    def test_page91_openthai_qwen27b_headerless_pipe_table_and_cer_nospace(self) -> None:
        from ocr_benchmark.dataset import extract_ground_truth_table
        from ocr_benchmark.table_parser import canonicalize_table_grid, extract_tables_and_segments

        gt = (
            "| | | | | | | | | | | |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
            "| PR107 | ชุด เปรียบเทียบ | 2.59 | 5.39 | 9.62 | 13.04 | 16.09 | 18.68 | 22.82 | 27.15 | 32.04 |\n"
            "| | Et. 2.5 เปอร์เซ็นต์ Pa | 2.58 | 5.22 | 9.26 | 13.42 | 16.91 | 20.27 | 24.05 | 28.32 | 32.33 |\n"
            "| GT1 | ชุด เปรียบเทียบ | 2.60 | 5.50 | 9.10 | 12.36 | 15.30 | 18.59 | 24.33 | 28.32 | 33.80 |\n"
            "| | Et. 2.5 เปอร์เซ็นต์ Pa | 2.80 | 6.00 | 10.27 | 14.39 | 18.25 | 22.4 | 26.18 | 29.12 | 32.75 |\n"
            "| PB217 | ชุด เปรียบเทียบ | 3.01 | 6.05 | 9.79 | 13.26 | 17.85 | 21.90 | 29.54 | 37.39 | 46.60 |\n"
            "| | Et. 2.5 เปอร์เซ็นต์ Pa | 3.05 | 6.05 | 10.27 | 14.30 | 20.20 | 26.28 | 32.52 | 37.89 | 46.30 |\n"
            "| PB260 | ชุด เปรียบเทียบ | 3.67 | 8.02 | 12.45 | 18.23 | 22.77 | 26.44 | 35.96 | 43.11 | 50.03 |\n"
            "| | Et. 2.5 เปอร์เซ็นต์ Pa | 3.83 | 8.43 | 13.79 | 20.12 | 26.23 | 32.52 | 37.58 | 42.93 | 48.84 |\n\n"
            "สรุปผลการทดลอง พบว่า ผลของการกระตุ้นแก๊สเอทธิลีนในระบบ LFT การใช้แก๊สหรือ GST ประสบความสำเร็จ ทำให้ได้รับผลผลิตสูง ลดการสิ้นเปลืองของเปลือก "
            "การเจาะแก๊สเอทธิลีนของยางพันธุ์ RRIC100 ทำให้ปริมาณผลผลิตน้ำยางต่ำ การใช้แก๊สในปริมาณที่ถี่ทำให้เกิดอาการเปลือกแห้งเพิ่มมากขึ้น "
            "และสิ้นเปลืองเปลือกมากกว่าชุดควบคุม (ชุดเปรียบเทียบ) **Silpi, *et. al.* (2006)** ศึกษากลไกการกระจายตัวของน้ำตาลซูโครสในยางพารา 3 พันธุ์ คือ RRIM600, PB25 และ GT1 "
            "ซึ่งได้รับผลกระทบจากการกระตุ้นน้ำยางต่อเนื้อไม้ มีวิธีการ ได้แก่ วัดความยาวรอบลำต้น ใช้ระบบกรีดแบบ ½ S d/3 6d/7 คือ ชุดเปรียบเทียบ, ½ S d/3 6d/7 Et 2.5 เปอร์เซ็นต์ 5/y "
            "และ ½ S d/3 6d/7 Et 2.5เปอร์เซ็นต์ 12/y ผลการทดลอง พบว่า การใช้ระบบ ชุดเปรียบเทียบ มีความแตกต่างกัน 3 พันธุ์ GT1 ให้ผลผลิต 13.7 กรัม/ต้น/ครั้งกรีด, "
            "พันธุ์ RRIM600 ให้ผลผลิต 40.3 กรัม/ต้น/ครั้งกรีด และ พันธุ์ PB235 ให้ผลผลิต 54.1 กรัม/ต้น/ครั้งกรีด การใช้ระบบ Et 5/y สำหรับพันธุ์ GT1 ให้ผลผลิต 19.9 กรัม/ต้น/ครั้งกรีด, "
            "พันธุ์ RRIM600 ให้ผลผลิต 40.0 กรัม/ต้น/ครั้งกรีด และ พันธุ์ PB235 ให้ผลผลิต 39.7 กรัม/ต้น/ครั้งกรีด\n"
            "91 | ห น้ า"
        )
        pred = (
            "| | | | 2.59 | 5.39 | 9.62 | 13.04 | 16.09 | 18.68 | 22.82 | 27.15 | 32.04 |\n"
            "| PR107 | ชุดเปรียบเทียบ | | | | | | | | | | |\n"
            "| | Et. 2.5 เปรอร์เซ็นต์ Pa | | 2.58 | 5.22 | 9.26 | 13.42 | 16.91 | 20.27 | 24.05 | 28.32 | 32.33 |\n"
            "| | | | | | | | | | | | |\n"
            "| | | | 2.60 | 5.50 | 9.10 | 12.36 | 15.30 | 18.59 | 24.33 | 28.32 | 33.80 |\n"
            "| GT1 | ชุดเปรียบเทียบ | | | | | | | | | | |\n"
            "| | Et. 2.5 เปรอร์เซ็นต์ Pa | | 2.80 | 6.00 | 10.27 | 14.39 | 18.25 | 22.4 | 26.18 | 29.12 | 32.75 |\n"
            "| | | | | | | | | | | | |\n"
            "| | | | 3.01 | 6.05 | 9.79 | 13.26 | 17.85 | 21.90 | 29.54 | 37.39 | 46.60 |\n"
            "| PB217 | ชุดเปรียบเทียบ | | | | | | | | | | |\n"
            "| | Et. 2.5 เปรอร์เซ็นต์ Pa | | 3.05 | 6.05 | 10.27 | 14.30 | 20.20 | 26.28 | 32.52 | 37.89 | 46.30 |\n"
            "| | | | | | | | | | | | |\n"
            "| | | | 3.67 | 8.02 | 12.45 | 18.23 | 22.77 | 26.44 | 35.96 | 43.11 | 50.03 |\n"
            "| PB260 | ชุดเปรียบเทียบ | | | | | | | | | | |\n"
            "| | Et. 2.5 เปรอร์เซ็นต์ Pa | | 3.83 | 8.43 | 13.79 | 20.12 | 26.23 | 32.52 | 37.58 | 42.93 | 48.84 |\n\n"
            "สรุปผลการทดลอง พบว่า ผลของการกระตุ้นแก๊สเอทิลิเนในระบบ LFT การใช้แก๊สหรือ GST ประสบความสำเร็จ ทำให้ได้รับผลผลิตสูง ลดการสิ้นเปลืองของเปลือก "
            "การเจาะแก๊สเอทิลิเนของยางพันธุ์ RRIC100 ทำให้ปริมาณผลผลิตน้อยลง การใช้แก๊สในปริมาณที่สิ่ทำให้เกิดอาการเปลือกแห้งเพิ่มมากขึ้น "
            "และสิ้นเปลืองเปลือกมากกว่าชุดควบคุม (ชุดเปรียบเทียบ) Silpi, et. al. (2006) ศึกษาจากไกการกระจายตัวของน้ำตาลซูโครสในยางพารา 3 พันธุ์ คือ RRIM600, PB25 และ GT1 "
            "ซึ่งได้รับผลกระทบจากการกระตุ้นน้ำยางต่อเนื่องไม่มีวิธีการ ได้แก่ วัดความยาวรอบลำต้น ใช้ระบบกรีดแบบ ½ S d/3 6d/7 คือ ชุดเปรียบเทียบ, ½ S d/3 6d/7 Et 2.5 เปรอร์เซ็นต์ 5/y "
            "และ ½ S d/3 6d/7 Et 2.5 เปรอร์เซ็นต์ 12/y ผลการทดลองพบว่า การใช้ระบบ ชุดเปรียบเทียบ มีความแตกต่างกัน 3 พันธุ์ GT1 ให้ผลผลิต 13.7 กรัม/ต้น/ครั้งกรีด, "
            "พันธุ์ RRIM600 ให้ผลผลิต 40.3 กรัม/ต้น/ครั้งกรีด และ พันธุ์ PB235 ให้ผลผลิต 54.1 กรัม/ต้น/ครั้งกรีด การใช้ระบบ Et 5/y สำหรับพันธุ์ GT1 ให้ผลผลิต 19.9 กรัม/ต้น/ครั้งกรีด, "
            "พันธุ์ RRIM600 ให้ผลผลิต 40.0 กรัม/ต้น/ครั้งกรีด และ พันธุ์ PB235 ให้ผลผลิต 39.7 กรัม/ต้น/ครั้งกรีด"
        )

        gt_tbl_block = extract_ground_truth_table({}, gt)
        self.assertNotIn("91 | ห น้ า", gt_tbl_block)
        self.assertNotIn("สรุปผลการทดลอง", gt_tbl_block)

        _, gt_tbls = extract_tables_and_segments(gt)
        _, pred_tbls = extract_tables_and_segments(pred)
        self.assertEqual(len(gt_tbls), 1)
        self.assertEqual(len(pred_tbls), 1)
        self.assertEqual(len(pred_tbls[0].rows), 15)
        self.assertEqual(canonicalize_table_grid(gt_tbls[0]).num_rows, 8)
        self.assertEqual(canonicalize_table_grid(pred_tbls[0]).num_rows, 8)

        pm, _, _, _ = evaluate_page("default__p091", "default", gt, pred, latency_ms=100.0, gt_table_raw=gt_tbl_block)
        self.assertEqual(pm.pred_table_count, 1)
        self.assertEqual(pm.table_order_mode, "row_major")
        self.assertEqual(pm.char_edits, 42)
        self.assertAlmostEqual(pm.cer * 100.0, 2.61, places=2)
        self.assertAlmostEqual(pm.cer_nospace * 100.0, 2.20, places=2)
        self.assertIsNotNone(pm.teds)
        self.assertIsNotNone(pm.teds_canonical)
        self.assertLess(float(pm.teds or 0.0), float(pm.teds_canonical or 0.0))
        self.assertAlmostEqual(float(pm.teds_canonical_struct or 0.0), 1.0, places=5)
        self.assertGreater(float(pm.teds_canonical or 0.0), 0.98)

    def test_headerless_inner_pipe_table_without_outer_pipes(self) -> None:
        from ocr_benchmark.table_parser import compute_canonical_teds_score, extract_tables_and_segments

        inner_pipe_pred = (
            "วัดแม่หล่วง (ร้าง) ๑-๑ | วัดร้าง | ภาคเหนือ | จังหวัดลำปาง | อำเภอแม่เมาะ | ตำบลนาสัก | โฉนด | ๑๙๐๑๕ | ๐ | ๑ | ๕๘๐ | ๑๐๔.๘๐\n"
            "วัดแม่หล่วง (ร้าง) ๑-๒ | วัดร้าง | ภาคเหนือ | จังหวัดลำปาง | อำเภอแม่เมาะ | ตำบลนาสัก | โฉนด | ๑๙๐๑๖ | ๐ | ๑ | ๗๒.๐๐ | ๑๗๒.๐๐\n"
            "91 | ห น้ า"
        )
        gt_md = (
            "| | | | | | | | | | | |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
            "| วัดแม่หล่วง (ร้าง) ๑-๑ | วัดร้าง | ภาคเหนือ | จังหวัดลำปาง | อำเภอแม่เมาะ | ตำบลนาสัก | โฉนด | ๑๙๐๑๕ | ๐ | ๑ | ๕๘๐ | ๑๐๔.๘๐ |\n"
            "| วัดแม่หล่วง (ร้าง) ๑-๒ | วัดร้าง | ภาคเหนือ | จังหวัดลำปาง | อำเภอแม่เมาะ | ตำบลนาสัก | โฉนด | ๑๙๐๑๖ | ๐ | ๑ | ๗๒.๐๐ | ๑๗๒.๐๐ |"
        )
        _, pred_tbls = extract_tables_and_segments(inner_pipe_pred)
        _, gt_tbls = extract_tables_and_segments(gt_md)
        self.assertEqual(len(pred_tbls), 1)
        self.assertEqual(pred_tbls[0].num_rows, 2)  # 91 | ห น้ า must not be absorbed
        self.assertEqual(pred_tbls[0].num_cols, 12)
        self.assertTrue(pred_tbls[0].grid_strict_valid)
        t_can, t_struct = compute_canonical_teds_score(gt_tbls, pred_tbls)
        self.assertAlmostEqual(t_can, 1.0, places=5)
        self.assertAlmostEqual(t_struct, 1.0, places=5)

    def test_subrow_merge_positive_vs_negative_and_latex_raw_premerge(self) -> None:
        from ocr_benchmark.table_parser import canonicalize_table_grid, extract_tables_and_segments

        # 1. Positive M1: headless right-side numeric row followed by left-side label row
        md_m1 = (
            "| | | 2.59 | 5.39 | 9.62 |\n"
            "| PR107 | ชุดเปรียบเทียบ | | | |"
        )
        _, t_m1 = extract_tables_and_segments(md_m1)
        self.assertEqual(len(t_m1[0].rows), 2)  # Raw preserves pre-merge rows
        can_m1 = canonicalize_table_grid(t_m1[0])
        self.assertEqual(len(can_m1.rows), 1)
        self.assertEqual([c.text for c in can_m1.rows[0]], ["PR107", "ชุดเปรียบเทียบ", "2.59", "5.39", "9.62"])

        # 2. Negative M1: group header row (left label only) ABOVE data row (right numbers only) must stay 2 rows
        md_group_header = (
            "| PR107 | | | |\n"
            "| | 2.59 | 5.39 | 9.62 |"
        )
        _, t_grp = extract_tables_and_segments(md_group_header)
        can_grp = canonicalize_table_grid(t_grp[0])
        self.assertEqual(len(can_grp.rows), 2)

        # 3. Negative M1/M2: explicit blank divider row or \hline rule barrier prevents merging
        md_divider = (
            "| | | 2.59 | 5.39 |\n"
            "| | | | |\n"
            "| PR107 | ชุดเปรียบเทียบ | | |"
        )
        _, t_div = extract_tables_and_segments(md_divider)
        can_div = canonicalize_table_grid(t_div[0])
        self.assertEqual(len(can_div.rows), 2)

        latex_rule_barrier = (
            r"\begin{tabular}{|l|c|c|c|}" "\n"
            r" & & 2.59 & 5.39 \\" "\n"
            r"\hline" "\n"
            r"PR107 & ชุดเปรียบเทียบ & & \\" "\n"
            r"\end{tabular}"
        )
        _, t_lat_bar = extract_tables_and_segments(latex_rule_barrier)
        self.assertEqual(len(t_lat_bar[0].rows), 2)
        self.assertEqual(len(canonicalize_table_grid(t_lat_bar[0]).rows), 2)

        # 4. LaTeX raw pre-merge accessibility vs canonical M2 merge
        latex_wrapped = (
            r"\begin{tabular}{|c|p{6cm}|c|}" "\n"
            r"\hline" "\n"
            r"1. & \textbf{กลไกการรองรับ} & 1 หลักสูตร \\" "\n"
            r"   & ทักษะด้านดิจิทัล & \\" "\n"
            r"\hline" "\n"
            r"\end{tabular}"
        )
        _, t_wrap = extract_tables_and_segments(latex_wrapped)
        self.assertEqual(len(t_wrap[0].rows), 2)  # Raw keeps pre-merge physical rows
        can_wrap = canonicalize_table_grid(t_wrap[0])
        self.assertEqual(len(can_wrap.rows), 1)
        self.assertEqual(can_wrap.rows[0][1].text, "กลไกการรองรับทักษะด้านดิจิทัล")

        # 5. Overflow guard: overflowing table stays unmerged and retains phantom cols
        html_ov = (
            "<table>"
            "<tr><th>A</th><th></th><th>C</th></tr>"
            "<tr><td></td><td></td><td>2.59</td><td>EXTRA</td></tr>"
            "<tr><td>PR107</td><td></td><td></td></tr>"
            "</table>"
        )
        _, t_ov = extract_tables_and_segments(html_ov)
        self.assertTrue(t_ov[0].has_row_overflow)
        can_ov = canonicalize_table_grid(t_ov[0])
        self.assertEqual(len(can_ov.rows), 3)
        self.assertEqual(len(can_ov.rows[0]), 4)

    def test_cross_format_canonical_teds_html_latex_markdown_dummy_header(self) -> None:
        from ocr_benchmark.table_parser import compute_canonical_teds_score, extract_tables_and_segments

        md_dummy_hdr = (
            "| | | | |\n"
            "| --- | --- | --- | --- |\n"
            "| PR107 | ชุดเปรียบเทียบ | 2.59 | 5.39 |\n"
            "| | Et. 2.5 เปอร์เซ็นต์ Pa | 2.58 | 5.22 |"
        )
        html_rowspan = (
            "<table>"
            "<tr><td rowspan=\"2\">PR107</td><td>ชุดเปรียบเทียบ</td><td>2.59</td><td>5.39</td></tr>"
            "<tr><td>Et. 2.5 เปอร์เซ็นต์ Pa</td><td>2.58</td><td>5.22</td></tr>"
            "</table>"
        )
        latex_multirow = (
            r"\begin{tabular}{|l|l|c|c|}" "\n"
            r"\hline" "\n"
            r"\multirow{2}{*}{PR107} & ชุดเปรียบเทียบ & 2.59 & 5.39 \\" "\n"
            r" & Et. 2.5 เปอร์เซ็นต์ Pa & 2.58 & 5.22 \\" "\n"
            r"\hline" "\n"
            r"\end{tabular}"
        )

        _, tbl_md = extract_tables_and_segments(md_dummy_hdr)
        _, tbl_html = extract_tables_and_segments(html_rowspan)
        _, tbl_latex = extract_tables_and_segments(latex_multirow)

        for pred_tbls in (tbl_html, tbl_latex):
            t_can, ts_can = compute_canonical_teds_score(tbl_md, pred_tbls)
            self.assertAlmostEqual(t_can, 1.0, places=5)
            self.assertAlmostEqual(ts_can, 1.0, places=5)
        t_hl, ts_hl = compute_canonical_teds_score(tbl_html, tbl_latex)
        self.assertAlmostEqual(t_hl, 1.0, places=5)
        self.assertAlmostEqual(ts_hl, 1.0, places=5)

    def test_tesseract_na_unranked_vs_table_capable_zero_and_reevaluate_adapters(self) -> None:
        from dataclasses import asdict
        from llm_benchmark.monitor import diagnose_bottleneck, summarize_system_samples
        from ocr_benchmark.postprocessors import is_model_table_capable
        from ocr_benchmark.report import build_model_result_payload, save_leaderboard_and_report
        from ocr_benchmark.runner import re_evaluate_run

        gt_page = (
            "| หัวข้อ | ค่า |\n| --- | --- |\n| ก | 10 |\n\nสรุปผลการทดลอง"
        )
        plain_pred = "หัวข้อ ค่า ก 10 สรุปผลการทดลอง"

        tess_spec = OCRModelSpec(
            name="tesseract5-tha",
            display_name="Tesseract 5",
            engine_type="tesseract",
            engine_options={"postprocess_profile": "plain_ocr", "table_capable": False},
        )
        qwen_spec = OCRModelSpec(
            name="openthai2.0-qwen3.8-27b",
            display_name="OpenThai 2.0 Qwen3.8-27B (BF16)",
            engine_type="vllm_vision",
            engine_options={"postprocess_profile": "general_vlm", "table_capable": True},
        )
        self.assertFalse(is_model_table_capable(tess_spec))
        self.assertTrue(is_model_table_capable(qwen_spec))

        pm_tess, _, _, _ = evaluate_page(
            "doc_1", "cfg", gt_page, plain_pred, 50.0, gt_table_raw=gt_page, table_capable=False
        )
        pm_qwen_fail, _, _, _ = evaluate_page(
            "doc_1", "cfg", gt_page, plain_pred, 50.0, gt_table_raw=gt_page, table_capable=True
        )
        self.assertIsNone(pm_tess.teds)
        self.assertIsNone(pm_tess.teds_canonical)
        self.assertEqual(pm_qwen_fail.teds, 0.0)
        self.assertEqual(pm_qwen_fail.teds_canonical, 0.0)

        agg_tess = aggregate_model_metrics([pm_tess], total_inference_s=1.0, table_capable=False)
        agg_qwen = aggregate_model_metrics([pm_qwen_fail], total_inference_s=1.0, table_capable=True)
        self.assertIsNone(agg_tess.avg_teds)
        self.assertIsNone(agg_tess.avg_teds_canonical)
        self.assertEqual(agg_tess.gt_table_pages, 1)
        self.assertEqual(agg_tess.pages_with_pred_tables, 0)
        self.assertEqual(agg_qwen.avg_teds, 0.0)
        self.assertEqual(agg_qwen.avg_teds_canonical, 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "data"
            out_dir = tmp_path / "out"
            run_dir = out_dir / "run_fair"
            data_dir.mkdir(parents=True, exist_ok=True)
            sys_sum = summarize_system_samples([])
            bneck = diagnose_bottleneck(sys_sum)

            # Check report ranking & formatting
            written = save_leaderboard_and_report(
                run_dir=run_dir,
                run_id="run_fair",
                bench_config=OCRBenchmarkConfig(data_dir=str(data_dir), output_dir=str(out_dir)),
                manifest={"dataset_id": "ds", "sample_size": 1, "total_human_verified_found": 1},
                model_results=[
                    build_model_result_payload(tess_spec, agg_tess, sys_sum, bneck, {}, run_dir, run_dir),
                    build_model_result_payload(qwen_spec, agg_qwen, sys_sum, bneck, {}, run_dir, run_dir),
                ],
            )
            rep_md = written["report_md"].read_text(encoding="utf-8")
            self.assertIn("CER-NoSpace (%)", rep_md)
            self.assertIn("TEDS-Norm (%)", rep_md)
            self.assertIn("| - | `tesseract5-tha` | N/A (Plain OCR) | N/A | N/A | 1 | 0 / 0 |", rep_md)
            self.assertIn("| 1 | `openthai2.0-qwen3.8-27b` | **0.00%** | 0.00% | **0.00%** |", rep_md)

            # Check offline re_evaluate_run invokes GeneralVlmPostProcessor (<think> + fence stripping)
            model_dir = run_dir / "models" / "openthai2_0-qwen3_8-27b"
            model_dir.mkdir(parents=True, exist_ok=True)
            raw_vlm_pred = "<think>internal chain of thought</think>\n```markdown\n| หัวข้อ | ค่า |\n| --- | --- |\n| ก | 10 |\n\nสรุปผลการทดลอง\n```"
            pm_bad, _, _, _ = evaluate_page("doc_1", "cfg", gt_page, raw_vlm_pred, 50.0, gt_table_raw=gt_page, table_capable=True)
            rec = {
                "sample_index": 0,
                "doc_id": "doc_1",
                "config_name": "cfg",
                "image_path": str(tmp_path / "missing.png"),
                "ground_truth": gt_page,
                "ground_truth_table": "",
                "prediction": raw_vlm_pred,
                "pred_boxes": [],
                "metrics": asdict(pm_bad),
            }
            (model_dir / "predictions.jsonl").write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
            (run_dir / "sample_manifest_100.json").write_text(
                json.dumps(
                    {
                        "dataset_id": "ds",
                        "total_human_verified_found": 1,
                        "sample_size": 1,
                        "samples": [{"sample_index": 0, "doc_id": "doc_1", "ground_truth": gt_page}],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            res = re_evaluate_run(
                bench_config=OCRBenchmarkConfig(data_dir=str(data_dir), output_dir=str(out_dir), save_diff_images=False),
                run_id="run_fair",
                configured_models={"openthai2.0-qwen3.8-27b": qwen_spec},
                save_diffs=False,
            )
            q_res = next(r for r in res["results"] if r["model"]["name"] == "openthai2.0-qwen3.8-27b")["metrics"]
            self.assertAlmostEqual(q_res["micro_cer"], 0.0, places=5)
            self.assertAlmostEqual(q_res["micro_cer_nospace"], 0.0, places=5)
            self.assertAlmostEqual(q_res["avg_teds_canonical"], 1.0, places=5)
            saved_rec = json.loads((model_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(saved_rec["prediction_raw"], raw_vlm_pred)
            self.assertNotIn("<think>", saved_rec["prediction"])
            self.assertNotIn("```", saved_rec["prediction"])


if __name__ == "__main__":
    unittest.main()
