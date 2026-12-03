"""
Ethical Eye Model Quantization & Optimization Pipeline.
Quantizes transformer models using PyTorch Dynamic Quantization (INT8),
reducing memory usage and accelerating CPU inference.
"""

import os
import sys
import time
from pathlib import Path
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from transformers import AutoModelForSequenceClassification, AutoTokenizer

def quantize_distilbert():
    source_dir = ROOT_DIR / "models" / "transformer" / "distilbert_ethical_eye"
    target_dir = ROOT_DIR / "models" / "transformer" / "distilbert_int8"
    
    if not source_dir.exists():
        print(f"Source model not found at {source_dir}")
        return

    print("=" * 60)
    print("QUANTIZING DISTILBERT TRANSFORMER MODEL (FP32 -> INT8)")
    print("=" * 60)
    
    target_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n1. Loading baseline model...")
    t0 = time.perf_counter()
    model = AutoModelForSequenceClassification.from_pretrained(source_dir)
    tokenizer = AutoTokenizer.from_pretrained(source_dir)
    print(f"-> Model loaded in {(time.perf_counter() - t0):.2f}s")
    
    # Measure baseline size
    raw_size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 * 1024)
    print(f"-> Baseline model parameters size: {raw_size_mb:.1f} MB")
    
    # 2. Dynamic INT8 quantization
    print("\n2. Applying torch.ao.quantization.quantize_dynamic ({Linear}, qint8)...")
    t0 = time.perf_counter()
    quantized_model = torch.ao.quantization.quantize_dynamic(
        model,
        {torch.nn.Linear},
        dtype=torch.qint8
    )
    print(f"-> Quantization completed in {(time.perf_counter() - t0):.2f}s")
    
    # 3. Save quantized model and tokenizer
    torch.save(quantized_model.state_dict(), target_dir / "quantized_model.pt")
    tokenizer.save_pretrained(target_dir)
    
    # Measure file size
    saved_size_mb = (target_dir / "quantized_model.pt").stat().st_size / (1024 * 1024)
    print(f"-> Quantized model size on disk: {saved_size_mb:.1f} MB (Saved {(raw_size_mb - saved_size_mb):.1f} MB)")
    
    # 4. Latency benchmark
    sample_text = "HURRY! Your checkout expires in 2 minutes! Order now before items sell out!"
    inputs = tokenizer(sample_text, return_tensors="pt")
    
    # Warmup
    with torch.no_grad():
        for _ in range(5):
            _ = model(**inputs)
            _ = quantized_model(**inputs)
            
    # Measure baseline speed
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(50):
            _ = model(**inputs)
    baseline_lat_ms = ((time.perf_counter() - t0) / 50) * 1000
    
    # Measure quantized speed
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(50):
            _ = quantized_model(**inputs)
    quant_lat_ms = ((time.perf_counter() - t0) / 50) * 1000
    
    speedup = baseline_lat_ms / max(0.001, quant_lat_ms)
    print("\n3. Performance Comparison:")
    print(f"   Baseline Latency : {baseline_lat_ms:.2f} ms/query")
    print(f"   INT8 Latency     : {quant_lat_ms:.2f} ms/query")
    print(f"   Speedup Factor   : {speedup:.2f}x faster on CPU")
    print("=" * 60)

if __name__ == "__main__":
    quantize_distilbert()
