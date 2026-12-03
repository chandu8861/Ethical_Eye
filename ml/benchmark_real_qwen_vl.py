"""
Ethical Eye - Phase 4 Genuine Qwen Vision-Language SLM Runtime Benchmark.
Measures:
1. Local checkpoint disk size (models/qwen_vl_08b).
2. Cold startup / loading time into CPU RAM.
3. First-inference (cold) latency on real screenshot + DOM text.
4. Warm inference latency across multiple trials (median, p95, min, max).
5. Peak RAM consumption (process and system).
6. Success rate and Pydantic schema validation adherence.
7. Saves sample output to reports/phase4/sample_genuine_qwen_vl_output.json.
Generates:
- reports/phase4/runtime_benchmark.csv
- reports/phase4/resource_usage.csv
"""
import os
import sys
import time
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import psutil
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.qwen_multimodal import QwenMultimodalEngine, QwenAnalysisResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MODEL_DIR = ROOT_DIR / "models" / "qwen_vl_08b"
REPORTS_DIR = ROOT_DIR / "reports" / "phase4"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

def get_process_ram_mb():
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)

def run_benchmark():
    logger.info("Starting Genuine Qwen Vision-Language Benchmark...")
    ram_baseline = get_process_ram_mb()
    
    # 1. Checkpoint Size
    weight_files = list(MODEL_DIR.glob("*"))
    total_bytes = sum(f.stat().st_size for f in weight_files if f.is_file())
    model_size_mb = total_bytes / (1024 * 1024)
    logger.info("Qwen3.5-0.8B Checkpoint Disk Size: %.2f MB across %d files.", model_size_mb, len(weight_files))
    
    # 2. Engine Initialization & Loading Time
    engine = QwenMultimodalEngine(model_id=str(MODEL_DIR), device="cpu")
    t_load_0 = time.perf_counter()
    engine._lazy_load()
    t_load_1 = time.perf_counter()
    load_time_sec = t_load_1 - t_load_0
    ram_post_load = get_process_ram_mb()
    logger.info("Model loaded in %.2f seconds. RAM delta: +%.2f MB (Total RSS: %.2f MB).",
                load_time_sec, ram_post_load - ram_baseline, ram_post_load)
    
    # 3. Load Real Screenshot Evaluation Samples
    eval_csv = ROOT_DIR / "datasets" / "evaluation" / "multimodal_review.csv"
    df_eval = pd.read_csv(eval_csv)
    
    # Select first 4 valid instances with existing screenshots
    test_cases = []
    for _, row in df_eval.iterrows():
        img_rel = row.get("screenshot_path", "")
        img_full = ROOT_DIR / img_rel
        if img_full.exists():
            test_cases.append({
                "sample_id": row["sample_id"],
                "text": str(row.get("relevant_text", "")),
                "dom": str(row.get("dom_context", "")),
                "image_path": str(img_full),
                "category": row.get("ground_truth_category", "")
            })
        if len(test_cases) >= 3:
            break
            
    logger.info("Selected %d genuine test cases with verified screenshots.", len(test_cases))
    
    # 4. Execute Timed Inferences
    latencies = []
    success_count = 0
    fail_count = 0
    sample_response_saved = None
    peak_ram_observed = ram_post_load
    
    for i, tc in enumerate(test_cases):
        logger.info("Running inference %d/%d (Sample: %s, Category: %s)...", i+1, len(test_cases), tc["sample_id"], tc["category"])
        img = Image.open(tc["image_path"]).convert("RGB")
        # Resize to thumbnail max 256 for optimal CPU latency while preserving layout
        img.thumbnail((256, 256), Image.Resampling.LANCZOS)
        
        dom_elements = [
            {"text": tc["text"][:100], "selector": f".target-elem-{i}", "contrast_ratio": 4.5}
        ]
        
        t0 = time.perf_counter()
        try:
            resp = engine.analyze(
                image=img,
                page_text=tc["text"],
                dom_elements=dom_elements
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            latencies.append(elapsed_ms)
            success_count += 1
            cur_ram = get_process_ram_mb()
            if cur_ram > peak_ram_observed:
                peak_ram_observed = cur_ram
                
            logger.info("Inference %d finished in %.2f ms (Genuine VL: %s, Model: %s, Findings: %d).",
                        i+1, elapsed_ms, resp.is_genuine_multimodal, resp.model_name, len(resp.findings))
            
            if sample_response_saved is None:
                sample_response_saved = resp.model_dump()
        except Exception as e:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            latencies.append(elapsed_ms)
            fail_count += 1
            logger.error("Inference %d failed after %.2f ms: %s", i+1, elapsed_ms, e)
            
    # Calculate Latency Metrics
    cold_start_ms = latencies[0] if latencies else 0.0
    warm_latencies = latencies[1:] if len(latencies) > 1 else latencies
    median_warm_ms = float(np.median(warm_latencies)) if warm_latencies else 0.0
    p95_warm_ms = float(np.percentile(warm_latencies, 95)) if warm_latencies else 0.0
    min_latency_ms = float(np.min(latencies)) if latencies else 0.0
    max_latency_ms = float(np.max(latencies)) if latencies else 0.0
    
    # Save Sample Output JSON
    if sample_response_saved:
        sample_path = REPORTS_DIR / "sample_genuine_qwen_vl_output.json"
        with open(sample_path, "w", encoding="utf-8") as f:
            json.dump(sample_response_saved, f, indent=2)
        logger.info("Saved sample genuine Qwen VL output to %s", sample_path)
        
    # Save runtime_benchmark.csv
    benchmark_df = pd.DataFrame([{
        "metric_name": "model_architecture",
        "value": "Qwen/Qwen3.5-0.8B",
        "unit": "architecture_id"
    }, {
        "metric_name": "modality",
        "value": "Vision-Language (Multimodal)",
        "unit": "RGB Screenshot + Text + DOM"
    }, {
        "metric_name": "model_checkpoint_size_mb",
        "value": round(model_size_mb, 2),
        "unit": "MB"
    }, {
        "metric_name": "model_loading_time_sec",
        "value": round(load_time_sec, 2),
        "unit": "seconds"
    }, {
        "metric_name": "cold_first_inference_ms",
        "value": round(cold_start_ms, 2),
        "unit": "ms"
    }, {
        "metric_name": "warm_median_latency_ms",
        "value": round(median_warm_ms, 2),
        "unit": "ms"
    }, {
        "metric_name": "warm_p95_latency_ms",
        "value": round(p95_warm_ms, 2),
        "unit": "ms"
    }, {
        "metric_name": "min_latency_ms",
        "value": round(min_latency_ms, 2),
        "unit": "ms"
    }, {
        "metric_name": "max_latency_ms",
        "value": round(max_latency_ms, 2),
        "unit": "ms"
    }, {
        "metric_name": "successful_inferences",
        "value": success_count,
        "unit": "count"
    }, {
        "metric_name": "failed_inferences",
        "value": fail_count,
        "unit": "count"
    }, {
        "metric_name": "success_rate_percent",
        "value": round(100.0 * success_count / max(1, success_count + fail_count), 2),
        "unit": "%"
    }])
    benchmark_path = REPORTS_DIR / "runtime_benchmark.csv"
    benchmark_df.to_csv(benchmark_path, index=False)
    logger.info("Saved runtime benchmark to %s", benchmark_path)
    
    # Save resource_usage.csv
    sys_mem = psutil.virtual_memory()
    resource_df = pd.DataFrame([{
        "resource_category": "Process Initial RAM (Baseline)",
        "measured_value_mb": round(ram_baseline, 2),
        "notes": "Before model weights instantiation"
    }, {
        "resource_category": "Process Post-Load RAM",
        "measured_value_mb": round(ram_post_load, 2),
        "notes": "After Qwen3.5-0.8B safetensors loaded on CPU"
    }, {
        "resource_category": "Model Working Memory Delta",
        "measured_value_mb": round(ram_post_load - ram_baseline, 2),
        "notes": "bfloat16 weights + processor tokenizer memory"
    }, {
        "resource_category": "Process Peak RAM (Inference)",
        "measured_value_mb": round(peak_ram_observed, 2),
        "notes": "Maximum RSS observed during multimodal forward pass"
    }, {
        "resource_category": "System Total Physical RAM",
        "measured_value_mb": round(sys_mem.total / (1024 * 1024), 2),
        "notes": "Host machine physical memory"
    }, {
        "resource_category": "System Available RAM (Current)",
        "measured_value_mb": round(sys_mem.available / (1024 * 1024), 2),
        "notes": "Headroom available for backend and browser"
    }])
    resource_path = REPORTS_DIR / "resource_usage.csv"
    resource_df.to_csv(resource_path, index=False)
    logger.info("Saved resource usage to %s", resource_path)

if __name__ == "__main__":
    run_benchmark()
