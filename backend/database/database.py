"""
Database configuration and SQLite models for Ethical Eye.
Stores:
- Scans: scan_id, timestamp, website_origin, page_title, risk_score, scan_status, model_version
- Findings: finding_id, scan_id, pattern_category, pattern_subtype, evidence, confidence, severity, detector, explanation, element_selector, feedback_status
- Feedback: user verification / false positive reports
"""
import os
import json
import sqlite3
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DB_PATH = ROOT_DIR / "backend" / "ethical_eye.db"

def init_db(db_path: Path = DB_PATH):
    """Initialize SQLite database schema with indexes and migration support"""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()
    
    # 1. Scans Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS scans (
        scan_id TEXT PRIMARY KEY,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
        website_origin TEXT NOT NULL,
        page_title TEXT,
        risk_score REAL NOT NULL,
        risk_level TEXT NOT NULL,
        findings_count INTEGER DEFAULT 0,
        scan_status TEXT DEFAULT 'completed',
        model_version TEXT DEFAULT '1.0.0'
    )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_scans_origin ON scans(website_origin)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_scans_timestamp ON scans(timestamp)")
    
    # 2. Findings Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS findings (
        finding_id TEXT PRIMARY KEY,
        scan_id TEXT NOT NULL,
        pattern_category TEXT NOT NULL,
        pattern_subtype TEXT,
        title TEXT NOT NULL,
        description TEXT NOT NULL,
        evidence TEXT NOT NULL,
        element_selector TEXT,
        confidence REAL NOT NULL,
        severity TEXT NOT NULL,
        detector TEXT NOT NULL,
        suggested_action TEXT,
        feedback_status TEXT DEFAULT 'unreviewed',
        FOREIGN KEY (scan_id) REFERENCES scans(scan_id) ON DELETE CASCADE
    )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_findings_scan_id ON findings(scan_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_findings_category ON findings(pattern_category)")
    
    # 3. Model Metadata Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS model_metadata (
        model_name TEXT PRIMARY KEY,
        model_version TEXT NOT NULL,
        training_date DATETIME,
        metrics TEXT,
        status TEXT DEFAULT 'active'
    )
    """)
    
    conn.commit()
    conn.close()

def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.row_factory = sqlite3.Row
    return conn

def save_scan(scan_data: Dict[str, Any], findings: List[Dict[str, Any]], db_path: Path = DB_PATH):
    """Atomically save a scan and its associated findings"""
    init_db(db_path)
    conn = get_connection(db_path)
    cursor = conn.cursor()
    try:
        cursor.execute("""
        INSERT INTO scans (scan_id, timestamp, website_origin, page_title, risk_score, risk_level, findings_count, scan_status, model_version)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            scan_data["scan_id"],
            scan_data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            scan_data["website_origin"],
            scan_data.get("page_title", ""),
            scan_data["risk_score"],
            scan_data["risk_level"],
            len(findings),
            scan_data.get("scan_status", "completed"),
            scan_data.get("model_version", "1.0.0")
        ))
        
        for f in findings:
            evidence_str = json.dumps(f.get("evidence", [])) if not isinstance(f.get("evidence"), str) else f.get("evidence")
            cursor.execute("""
            INSERT INTO findings (finding_id, scan_id, pattern_category, pattern_subtype, title, description, evidence, element_selector, confidence, severity, detector, suggested_action, feedback_status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                f["finding_id"],
                scan_data["scan_id"],
                f["pattern_category"],
                f.get("pattern_subtype", ""),
                f.get("title", ""),
                f.get("description", ""),
                evidence_str,
                f.get("element_selector", ""),
                f.get("confidence", 0.0),
                f.get("severity", "medium"),
                f.get("detector", "fusion"),
                f.get("suggested_action", ""),
                f.get("feedback_status", "unreviewed")
            ))
            
        conn.commit()
    finally:
        conn.close()

def get_history(limit: int = 50, db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    init_db(db_path)
    conn = get_connection(db_path)
    cursor = conn.cursor()
    try:
        cursor.execute("SELECT * FROM scans ORDER BY timestamp DESC LIMIT ?", (limit,))
        rows = cursor.fetchall()
        scans = []
        for r in rows:
            scan = dict(r)
            # Fetch findings for this scan
            cursor.execute("SELECT * FROM findings WHERE scan_id = ?", (scan["scan_id"],))
            finding_rows = cursor.fetchall()
            findings = []
            for fr in finding_rows:
                fd = dict(fr)
                try:
                    fd["evidence"] = json.loads(fd["evidence"])
                except Exception:
                    pass
                findings.append(fd)
            scan["findings"] = findings
            scans.append(scan)
        return scans
    finally:
        conn.close()

def clear_history(db_path: Path = DB_PATH):
    init_db(db_path)
    conn = get_connection(db_path)
    cursor = conn.cursor()
    try:
        cursor.execute("DELETE FROM findings")
        cursor.execute("DELETE FROM scans")
        conn.commit()
    finally:
        conn.close()

def update_feedback(finding_id: str, feedback_status: str, db_path: Path = DB_PATH) -> bool:
    init_db(db_path)
    conn = get_connection(db_path)
    cursor = conn.cursor()
    try:
        cursor.execute("UPDATE findings SET feedback_status = ? WHERE finding_id = ?", (feedback_status, finding_id))
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()

def get_stats(db_path: Path = DB_PATH) -> Dict[str, Any]:
    init_db(db_path)
    conn = get_connection(db_path)
    cursor = conn.cursor()
    try:
        cursor.execute("SELECT COUNT(*) FROM scans")
        total_scans = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(DISTINCT website_origin) FROM scans")
        websites_analyzed = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM findings")
        total_findings = cursor.fetchone()[0]
        
        cursor.execute("SELECT pattern_category, COUNT(*) FROM findings GROUP BY pattern_category")
        category_dist = dict(cursor.fetchall())
        
        cursor.execute("SELECT risk_level, COUNT(*) FROM scans GROUP BY risk_level")
        risk_dist = dict(cursor.fetchall())
        
        cursor.execute("SELECT AVG(risk_score) FROM scans")
        avg_risk_row = cursor.fetchone()[0]
        avg_risk = round(avg_risk_row, 1) if avg_risk_row is not None else 0.0
        
        return {
            "total_scans": total_scans,
            "websites_analyzed": websites_analyzed,
            "total_findings": total_findings,
            "average_risk_score": avg_risk,
            "category_distribution": category_dist,
            "risk_distribution": risk_dist,
        }
    finally:
        conn.close()
