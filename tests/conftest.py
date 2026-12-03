"""
Pytest configuration for Ethical Eye.
Distinguishes fast unit tests (with deterministic grounded fallback / mock mode)
from live neural model inference tests that execute real PyTorch forward passes.
"""
import os
import sys
from pathlib import Path
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Ensure CPU generation doesn't block automated test runs
os.environ["ETHICAL_EYE_ENV"] = "test"
os.environ["QWEN_MAX_NEW_TOKENS"] = "20"

from ml.qwen_multimodal import qwen_multimodal_engine

@pytest.fixture(autouse=True)
def setup_test_env(monkeypatch):
    """Ensure test runs remain 100% local with safe defaults."""
    monkeypatch.setenv("ETHICAL_EYE_ENV", "test")
    monkeypatch.setenv("QWEN_MAX_NEW_TOKENS", "20")
    # Enable fast deterministic grounded reasoning mode for unit tests
    qwen_multimodal_engine._fallback_mode = True
    qwen_multimodal_engine._is_loaded = True
