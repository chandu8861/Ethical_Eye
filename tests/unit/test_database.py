"""
Unit tests for Ethical Eye database operations and SQLite persistence.
"""
import pytest
import tempfile
from pathlib import Path
from backend.database.database import (
    init_db,
    save_scan,
    get_history,
    clear_history,
    update_feedback,
    get_stats
)

@pytest.fixture
def temp_db():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        db_path = Path(tmp.name)
    init_db(db_path)
    yield db_path
    if db_path.exists():
        db_path.unlink()

def test_database_lifecycle(temp_db):
    scan_data = {
        "scan_id": "test_scan_001",
        "website_origin": "https://testsite.com",
        "page_title": "Test Title",
        "risk_score": 75.5,
        "risk_level": "high",
        "model_version": "1.0.0"
    }
    findings = [
        {
            "finding_id": "find_001",
            "pattern_category": "confirmshaming",
            "pattern_subtype": "emotional_manipulation",
            "title": "Confirmshaming Test",
            "description": "Manipulative text found",
            "evidence": [{"type": "text", "value": "test", "source": "dom"}],
            "element_selector": "#test-btn",
            "confidence": 0.92,
            "severity": "high",
            "detector": "rule",
            "suggested_action": "Ignore",
            "feedback_status": "unreviewed"
        }
    ]
    
    # 1. Save scan
    save_scan(scan_data, findings, db_path=temp_db)
    
    # 2. Get history
    history = get_history(db_path=temp_db)
    assert len(history) == 1
    assert history[0]["scan_id"] == "test_scan_001"
    assert len(history[0]["findings"]) == 1
    assert history[0]["findings"][0]["finding_id"] == "find_001"
    
    # 3. Get stats
    stats = get_stats(db_path=temp_db)
    assert stats["total_scans"] == 1
    assert stats["websites_analyzed"] == 1
    assert stats["total_findings"] == 1
    assert stats["category_distribution"].get("confirmshaming") == 1
    
    # 4. Update feedback
    updated = update_feedback("find_001", "false_positive", db_path=temp_db)
    assert updated is True
    history_after = get_history(db_path=temp_db)
    assert history_after[0]["findings"][0]["feedback_status"] == "false_positive"
    
    # 5. Clear history
    clear_history(db_path=temp_db)
    assert len(get_history(db_path=temp_db)) == 0
    assert get_stats(db_path=temp_db)["total_scans"] == 0
