"""
Ethical Eye - Multi-Provider API Key Manager.

Manages runtime API keys for optional cloud vision/LLM providers:
- Local-Only (default, no key required)
- Gemini Flash
- Groq
- NVIDIA NIM
- OpenRouter

Keys are held in memory and optionally persisted to the project .env file.
Connectivity probes (test_provider) never send page content; they only reach
provider metadata/model endpoints to confirm a key is reachable.
"""
from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[2]
ENV_PATH = ROOT_DIR / ".env"

# Provider catalog: id -> {name, env var, metadata/test endpoint, requires key}
PROVIDER_CATALOG: Dict[str, Dict[str, Any]] = {
    "local": {
        "name": "Local-Only",
        "description": "100% on-device inference. No API key, no cloud traffic.",
        "requires_key": False,
    },
    "gemini_flash": {
        "name": "Gemini Flash",
        "description": "Google Gemini Flash via Generative Language API.",
        "env": "GEMINI_API_KEY",
        "test_url": "https://generativelanguage.googleapis.com/v1beta/models",
        "requires_key": True,
    },
    "groq": {
        "name": "Groq",
        "description": "Groq hosted LLMs via OpenAI-compatible API.",
        "env": "GROQ_API_KEY",
        "test_url": "https://api.groq.com/openai/v1/models",
        "requires_key": True,
    },
    "nvidia_nim": {
        "name": "NVIDIA NIM",
        "description": "NVIDIA NIM hosted inference API.",
        "env": "NVIDIA_API_KEY",
        "test_url": "https://integrate.api.nvidia.com/v1/models",
        "requires_key": True,
    },
    "openrouter": {
        "name": "OpenRouter",
        "description": "OpenRouter model gateway (e.g. Gemma 4 26B free).",
        "env": "OPENROUTER_API_KEY",
        "test_url": "https://openrouter.ai/api/v1/models",
        "requires_key": True,
    },
}

DEFAULT_PROVIDER = "local"
REQUEST_TIMEOUT_SEC = 10


class APIKeyManager:
    """In-memory multi-provider API key store with .env persistence."""

    def __init__(self):
        self._keys: Dict[str, str] = {}
        self._load_from_env()

    # ---------------------------------------------------------------- env
    def _load_from_env(self) -> None:
        for pid, info in PROVIDER_CATALOG.items():
            env_name = info.get("env")
            if not env_name:
                continue
            key = os.getenv(env_name, "").strip()
            if key and not key.startswith("your_"):
                self._keys[pid] = key

    def _read_env_lines(self) -> List[str]:
        if not ENV_PATH.exists():
            return []
        return ENV_PATH.read_text(encoding="utf-8").splitlines()

    def _write_env_line(self, key_var: str, key_val: str) -> None:
        try:
            lines = self._read_env_lines()
            new_lines = []
            key_set = False
            for line in lines:
                if line.startswith(f"{key_var}="):
                    new_lines.append(f"{key_var}={key_val}")
                    key_set = True
                else:
                    new_lines.append(line)
            if not key_set:
                new_lines.append(f"{key_var}={key_val}")
            ENV_PATH.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
        except Exception as e:
            logger.warning("Could not persist %s to .env: %s", key_var, e)

    # ---------------------------------------------------------------- CRUD
    def providers(self) -> List[Dict[str, Any]]:
        """Return provider catalog with configured status."""
        out: List[Dict[str, Any]] = []
        for pid, info in PROVIDER_CATALOG.items():
            configured = self.is_configured(pid)
            out.append(
                {
                    "id": pid,
                    "name": info["name"],
                    "provider": pid,
                    "requires_key": info.get("requires_key", False),
                    "configured": configured,
                    "description": info.get("description", ""),
                }
            )
        return out

    def is_configured(self, provider: str) -> bool:
        if provider not in PROVIDER_CATALOG:
            return False
        info = PROVIDER_CATALOG[provider]
        if not info.get("requires_key", False):
            return True
        key = self.get_key(provider)
        return bool(key and len(key) >= 10 and not key.startswith("your_"))

    def get_key(self, provider: str) -> str:
        return self._keys.get(provider, "")

    def set_key(
        self, provider: str, api_key: str, persist_to_disk: bool = True
    ) -> Dict[str, Any]:
        if provider not in PROVIDER_CATALOG:
            raise ValueError(f"Unknown provider: {provider}")
        info = PROVIDER_CATALOG[provider]
        cleaned = (api_key or "").strip()
        if info.get("requires_key", False):
            if not cleaned or len(cleaned) < 10:
                raise ValueError("Invalid API key format. Key must be at least 10 characters.")
        else:
            # Local-only mode does not require a key; clear any stored key.
            cleaned = ""
        self._keys[provider] = cleaned
        env_name = info.get("env")
        if env_name and persist_to_disk:
            if cleaned:
                os.environ[env_name] = cleaned
                self._write_env_line(env_name, cleaned)
            else:
                os.environ.pop(env_name, None)
        return {
            "provider": provider,
            "status": "saved",
            "configured": self.is_configured(provider),
            "message": f"{info['name']} key updated.",
        }

    def clear_key(self, provider: str) -> None:
        self._keys.pop(provider, None)
        info = PROVIDER_CATALOG.get(provider, {})
        env_name = info.get("env")
        if env_name:
            os.environ.pop(env_name, None)

    # ---------------------------------------------------------------- test
    def test_provider(
        self, provider: str, api_key: Optional[str] = None
    ) -> Dict[str, Any]:
        """Probe provider connectivity without sending page content.

        Returns {provider, configured, reachable, latency_ms, message}.
        Never raises for network failures; unreachable is reported gracefully.
        """
        if provider not in PROVIDER_CATALOG:
            return {
                "provider": provider,
                "configured": False,
                "reachable": False,
                "latency_ms": 0,
                "message": f"Unknown provider: {provider}",
            }
        info = PROVIDER_CATALOG[provider]
        key = (api_key or "").strip() or self.get_key(provider)
        configured = self.is_configured(provider) or bool(key)

        if provider == "local":
            return {
                "provider": "local",
                "configured": True,
                "reachable": True,
                "latency_ms": 0,
                "message": "Local-only mode: no network call required.",
            }
        if not info.get("requires_key", False):
            return {
                "provider": provider,
                "configured": configured,
                "reachable": configured,
                "latency_ms": 0,
                "message": "Provider reachable." if configured else "No API key configured.",
            }

        if not key or len(key) < 10:
            return {
                "provider": provider,
                "configured": False,
                "reachable": False,
                "latency_ms": 0,
                "message": "No API key configured for this provider.",
            }

        test_url = info.get("test_url")
        if not test_url:
            return {
                "provider": provider,
                "configured": configured,
                "reachable": False,
                "latency_ms": 0,
                "message": "No connectivity test endpoint configured.",
            }

        headers: Dict[str, str] = {"Accept": "application/json"}
        if provider == "gemini_flash":
            url = f"{test_url}?key={key}"
        else:
            url = test_url
            headers["Authorization"] = f"Bearer {key}"

        req = urllib.request.Request(url, headers=headers, method="GET")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SEC) as resp:
                body = resp.read(256).decode("utf-8", errors="replace")
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            ok = 200 <= resp.status < 300
            return {
                "provider": provider,
                "configured": configured,
                "reachable": ok,
                "latency_ms": latency_ms,
                "message": "Provider reachable." if ok else f"Unexpected status {resp.status}: {body[:80]}",
            }
        except urllib.error.HTTPError as e:
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            body = e.read(256).decode("utf-8", errors="replace") if hasattr(e, "read") else ""
            logger.warning("Provider %s connectivity test HTTP %d: %s", provider, e.code, body[:80])
            return {
                "provider": provider,
                "configured": configured,
                "reachable": 200 <= e.code < 300,
                "latency_ms": latency_ms,
                "message": f"HTTP {e.code}: {body[:80]}",
            }
        except Exception as e:  # network error, timeout, DNS
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            logger.warning("Provider %s connectivity test error: %s", provider, e)
            return {
                "provider": provider,
                "configured": configured,
                "reachable": False,
                "latency_ms": latency_ms,
                "message": f"Unreachable ({type(e).__name__}): {str(e)[:80]}",
            }


# Module-level singleton
api_key_manager = APIKeyManager()
