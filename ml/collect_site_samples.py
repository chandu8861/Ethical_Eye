"""
Ethical Eye - Site Sample Collection Helper (Phase 8).

Collects privacy-redacted DOM + screenshot samples for the v3 site registry into
datasets/evaluation/site_samples/<category>/<site_id>.json.

This script is runnable offline. It:
1. Loads datasets/evaluation/v3_site_registry.json
2. Validates the registry (18-24 sites, 6 classes, benign controls present, required fields)
3. Generates a privacy-safe sample JSON template per site (DOM snapshot skeleton,
   ground-truth labels from the registry, no sensitive fields)
4. Verifies zero sensitive fields (passwords/cookies/tokens/cc-*) in saved JSONs

Actual browser capture is intentionally a stub (no network/browser dependency) so
the script runs in CI without Playwright/Puppeteer. Wire a real capture step into
collect_site_sample() when a browser automation is available.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
REGISTRY_PATH = ROOT_DIR / "datasets" / "evaluation" / "v3_site_registry.json"
SAMPLES_DIR = ROOT_DIR / "datasets" / "evaluation" / "site_samples"

# Sensitive *field names* that must never appear as keys in saved samples.
SENSITIVE_KEY_RE = re.compile(
    r"(password|passwd|pwd|cc-|cvv|ssn|otp|token|cookie|secret|api.?key|access.?key)",
    re.IGNORECASE,
)

# Actual secret-looking *values* (API keys, credit-card numbers), not prose mentions.
SECRET_VALUE_RE = re.compile(
    r"(sk-or-[A-Za-z0-9]+|nvapi-[A-Za-z0-9_-]+|sk-[A-Za-z0-9]+|"
    r"\b\d{4}[- ]\d{4}[- ]\d{4}[- ]\d{4}\b|"
    r"\b(?:password|passwd|pwd|api.?key|secret|token)\s*[:=]\s*\S+)",
    re.IGNORECASE,
)

REQUIRED_SITE_FIELDS = ["site_id", "category", "class", "url", "is_benign_control", "expected_dark_patterns"]

EXPECTED_CLASSES = [
    "e_commerce",
    "travel_booking",
    "education",
    "finance_fintech",
    "utility_saas_downloads",
    "news_media",
]


def load_registry(path: Path = REGISTRY_PATH) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_registry(registry: Dict[str, Any]) -> List[str]:
    """Return a list of validation error messages (empty = valid)."""
    errors: List[str] = []
    sites = registry.get("sites", [])
    if not (18 <= len(sites) <= 24):
        errors.append(f"Expected 18-24 sites, found {len(sites)}")

    classes_seen = set()
    benign_seen = 0
    for i, site in enumerate(sites):
        for field in REQUIRED_SITE_FIELDS:
            if field not in site:
                errors.append(f"Site {i}: missing required field '{field}'")
        if not str(site.get("url", "")).startswith(("http://", "https://")):
            errors.append(f"Site {site.get('site_id', i)}: invalid url '{site.get('url')}'")
        classes_seen.add(site.get("class"))
        if site.get("is_benign_control"):
            benign_seen += 1

    missing_classes = set(EXPECTED_CLASSES) - classes_seen
    if missing_classes:
        errors.append(f"Missing classes: {sorted(missing_classes)}")
    if benign_seen < 1:
        errors.append("At least one benign control site is required")

    return errors


def _has_sensitive_fields(obj: Any, path: str = "") -> List[str]:
    """Recursively find sensitive field names or secret values in a JSON object.

    Flags sensitive dictionary keys (password, otp, cc-*, cvv, ...) and
    secret-looking values (API keys, credit-card numbers). Descriptive prose
    that merely mentions a sensitive term (e.g. "phone OTP") is not flagged.
    """
    hits: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key_path = f"{path}.{k}" if path else k
            if SENSITIVE_KEY_RE.search(str(k)):
                hits.append(key_path)
            hits.extend(_has_sensitive_fields(v, key_path))
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            hits.extend(_has_sensitive_fields(v, f"{path}[{idx}]"))
    elif isinstance(obj, str):
        if SECRET_VALUE_RE.search(obj):
            hits.append(path)
    return hits


def build_sample_template(site: Dict[str, Any], captured_at: Optional[str] = None) -> Dict[str, Any]:
    """Build a privacy-safe sample JSON template for a site (no browser capture)."""
    captured_at = captured_at or datetime.now(timezone.utc).isoformat()
    return {
        "site_id": site["site_id"],
        "category": site["category"],
        "class": site.get("class"),
        "url": site["url"],
        "captured_at": captured_at,
        "is_benign_control": bool(site.get("is_benign_control")),
        "screenshot_relpath": site.get("screenshot_relpath", f"screenshots/{site['site_id']}.jpg"),
        "dom_snapshot": {
            "elements": [],
            "text_blocks": [],
            "note": "Populate via browser capture (content.js extraction) before labeling."
        },
        "ground_truth": [
            {
                "selector": "",
                "dark_pattern_type": dp,
                "severity": "medium",
                "evidence_text": "",
                "modalities_expected": ["structural", "text", "visual"],
                "note": "Verify manually against rendered screenshot."
            }
            for dp in site.get("expected_dark_patterns", [])
        ],
        "privacy_redacted": True,
        "notes": site.get("dark_pattern_notes", ""),
    }


def collect_all_samples(registry: Optional[Dict[str, Any]] = None, write: bool = True) -> Dict[str, Any]:
    """Validate registry and generate sample templates for every site."""
    if registry is None:
        registry = load_registry()

    errors = validate_registry(registry)
    if errors:
        raise ValueError(f"Registry validation failed:\n- " + "\n- ".join(errors))

    sites = registry["sites"]
    written: List[str] = []
    privacy_issues: List[str] = []

    if write:
        SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    for site in sites:
        sample = build_sample_template(site)

        # Privacy check: zero sensitive fields in saved JSON
        sample_json = json.dumps(sample, ensure_ascii=False)
        issues = _has_sensitive_fields(sample)
        if issues:
            privacy_issues.append(f"{site['site_id']}: {issues}")

        if write:
            cat_dir = SAMPLES_DIR / site["category"]
            cat_dir.mkdir(parents=True, exist_ok=True)
            out_path = cat_dir / f"{site['site_id']}.json"
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(sample, f, indent=2, ensure_ascii=False)
            written.append(str(out_path))

    return {
        "registry_valid": True,
        "total_sites": len(sites),
        "benign_controls": sum(1 for s in sites if s.get("is_benign_control")),
        "classes": sorted({s["class"] for s in sites}),
        "samples_written": written,
        "privacy_issues": privacy_issues,
        "privacy_clean": len(privacy_issues) == 0,
    }


def main() -> None:
    registry = load_registry()
    report = collect_all_samples(registry, write=True)
    print(json.dumps({
        "registry_valid": report["registry_valid"],
        "total_sites": report["total_sites"],
        "benign_controls": report["benign_controls"],
        "classes": report["classes"],
        "samples_written": len(report["samples_written"]),
        "privacy_clean": report["privacy_clean"],
        "privacy_issues": report["privacy_issues"],
    }, indent=2))


if __name__ == "__main__":
    main()
