# Phase A Audit

Branch: feat/v3-multimodal-upgrade
Status: clean working tree at 8cf63d3

## Git
- `git branch --show-current`: feat/v3-multimodal-upgrade
- Recent commits: 8cf63d3, 3ff0c1f, ff2b053, 3d29ea6, bf417d7, 000fc2b, 7926e02, c61fbc8, 0763bdf, e08ca07, 251c783

## Size Audit
- Repo excluding `.git`, `.venv`, `models`: 34,998,907 bytes (~33.4 MB)
- Extension unpacked: 412,782 bytes (~394 KB)
- Models total: 1,991,719,852 bytes (~1.85 GB)

## Model Inventory
Present:
- models/text_optimized/* (TF-IDF vectorizer, binary/multiclass models, threshold config)
- models/ui_element_optimized/* (preprocessor, binary/multiclass models, metadata)
- models/qwen_local_05b/* (Qwen2.5-0.5B-Instruct text-only model)

Absent:
- models/qwen_vl_08b/* (required by 4 Qwen VL tests)
- models/yolo11n.onnx (YOLO hook falls back to OpenCV)
- all-MiniLM-L6-v2 ONNX (HF embedder not loaded; text ML uses TF-IDF fallback)

## YOLO / Local VLM
- `backend/detection/visual_yolo.py`: optional ONNX hook; falls back cleanly when `onnxruntime` or `models/yolo11n.onnx` is absent.
- `backend/detection/local_vlm.py`: lazy optional adapters for LFM2.5-VL-450M, SmolVLM2-256M, and Qwen3.5-0.8B; returns None when unavailable.

## Dataset Samples
- 24 samples across 6 categories (4 per category), all synthetic fixtures in `datasets/evaluation/site_samples/`.

## Tests
- `pytest -v tests/`: 81 passed, 4 skipped.
- The 4 skipped tests are `test_multimodal_vision.py` tests guarded by `@pytest.mark.skipif(not QWEN_VL_DIR.exists())`.
- `node --check extension/*.js`: pass.
