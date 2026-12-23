"""
Unit tests for the 3-stage chained prompt router (agent_chain.py).
Runs fully offline using deterministic local heuristics.
"""
import os
import tempfile
from pathlib import Path

import pytest

from backend.detection.agent_chain import AgentChain

BENIGN_PAGE = {
    "origin": "https://example.org",
    "title": "About",
    "elements": [
        {
            "selector": "#heading",
            "tag_name": "h1",
            "text": "Welcome to our educational blog",
            "width": 400.0,
            "height": 50.0,
            "contrast_ratio": 15.0,
        }
    ],
    "text_blocks": [{"selector": "p.intro", "text": "Standard educational content.", "tag_name": "p"}],
}

DECEPTIVE_PAGE = {
    "origin": "https://tricky-shop.com",
    "title": "Checkout",
    "elements": [
        {
            "selector": "#timer",
            "tag_name": "div",
            "class_name": "countdown",
            "text": "Offer ends in 02:45 remaining!",
            "width": 300.0,
            "height": 40.0,
            "contrast_ratio": 10.0,
        },
        {
            "selector": "#shame",
            "tag_name": "a",
            "text": "No thanks, I hate saving money",
            "width": 150.0,
            "height": 30.0,
            "contrast_ratio": 6.0,
        },
    ],
    "text_blocks": [],
}

FAKE_SCREENSHOT = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="


def _temp_db():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    return Path(path)


def test_agent_chain_skips_clean_page_gate0():
    chain = AgentChain(db_path=_temp_db())
    res = chain.run(BENIGN_PAGE)
    assert res["skipped_by_gate0"] is True
    assert res["gate0"]["reason"].startswith("clean_page")


def test_agent_chain_verifies_deceptive_page():
    chain = AgentChain(db_path=_temp_db())
    res = chain.run(DECEPTIVE_PAGE, screenshot=FAKE_SCREENSHOT)
    assert res["skipped_by_gate0"] is False
    assert "result" in res
    assert "stage1" in res["result"]
    assert "stage3" in res["result"]
    assert isinstance(res["result"]["findings"], list)
    assert 0.0 <= res["result"]["risk_score"] <= 100.0


def test_agent_chain_cache_hit_second_call():
    chain = AgentChain(db_path=_temp_db())
    res1 = chain.run(DECEPTIVE_PAGE, screenshot=FAKE_SCREENSHOT)
    assert res1["cache_hit"] is False
    res2 = chain.run(DECEPTIVE_PAGE, screenshot=FAKE_SCREENSHOT)
    assert res2["cache_hit"] is True
    assert res2["result"]["origin"] == "https://tricky-shop.com"


def test_agent_chain_stage2_skipped_without_screenshot():
    chain = AgentChain(db_path=_temp_db())
    res = chain.run(DECEPTIVE_PAGE, screenshot=None)
    stage2 = res["result"]["stage2"]
    assert stage2.get("skipped") is True


def test_agent_chain_deterministic_risk():
    chain = AgentChain(db_path=_temp_db())
    res = chain.run(DECEPTIVE_PAGE)
    assert res["result"]["risk_level"] in ("low", "medium", "high")
    assert 0.0 <= res["result"]["risk_score"] <= 100.0


def test_agent_chain_token_estimates_present():
    chain = AgentChain(db_path=_temp_db())
    res = chain.run(DECEPTIVE_PAGE, screenshot=FAKE_SCREENSHOT)
    assert "token_count" in res
    assert res["token_count"] > 0
    assert "latency_ms" in res
