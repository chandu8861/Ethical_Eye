import os
import time
import psutil
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_id = "Qwen/Qwen2.5-0.5B-Instruct"
save_dir = Path("models/qwen_local_05b")
save_dir.mkdir(parents=True, exist_ok=True)

print(f"Downloading/Loading {model_id}...")
t0 = time.perf_counter()
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float32,
    trust_remote_code=True,
    low_cpu_mem_usage=True
)
load_time = time.perf_counter() - t0
print(f"Loaded {model_id} in {load_time:.2f} seconds.")

# Save local copy so subsequent loads don't hit hub
tokenizer.save_pretrained(save_dir)
model.save_pretrained(save_dir)
print(f"Saved local weights to {save_dir}")
