import sqlite3
import json
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any

DB_PATH = Path("detection_history.db")


@contextmanager
def get_db():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db():
    with get_db() as conn:
        conn.execute('''
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                filename TEXT,
                model_name TEXT,
                num_objects INTEGER,
                processing_time REAL,
                confidence_avg REAL,
                image_width INTEGER,
                image_height INTEGER,
                classes_detected TEXT,
                result_json TEXT
            )
        ''')
        
        conn.execute('''
            CREATE TABLE IF NOT EXISTS model_versions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT,
                version TEXT,
                path TEXT,
                metrics TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        conn.commit()


def save_detection(
    filename: str,
    model_name: str,
    detections: List[Dict],
    processing_time: float,
    image_size: Dict[str, int]
):
    with get_db() as conn:
        if detections:
            confidences = [d['confidence'] for d in detections]
            avg_conf = sum(confidences) / len(confidences) if confidences else 0
            classes = list(set(d['class_name'] for d in detections))
        else:
            avg_conf = 0
            classes = []
        
        conn.execute('''
            INSERT INTO detections (
                filename, model_name, num_objects, processing_time,
                confidence_avg, image_width, image_height,
                classes_detected, result_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            filename,
            model_name,
            len(detections),
            processing_time,
            avg_conf,
            image_size['width'],
            image_size['height'],
            json.dumps(classes),
            json.dumps(detections)
        ))
        conn.commit()


def get_stats() -> Dict:
    with get_db() as conn:
        total = conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
        
        by_model = conn.execute('''
            SELECT 
                model_name,
                COUNT(*) as count,
                AVG(processing_time) as avg_time,
                AVG(confidence_avg) as avg_conf
            FROM detections
            GROUP BY model_name
        ''').fetchall()
        
        last_hour = conn.execute('''
            SELECT COUNT(*) FROM detections
            WHERE timestamp > datetime('now', '-1 hour')
        ''').fetchone()[0]
        
        return {
            "total_detections": total,
            "detections_last_hour": last_hour,
            "by_model": [dict(row) for row in by_model]
        }


def get_history(limit: int = 50) -> List[Dict]:
    with get_db() as conn:
        rows = conn.execute('''
            SELECT * FROM detections
            ORDER BY timestamp DESC
            LIMIT ?
        ''', (limit,)).fetchall()
        
        return [dict(row) for row in rows]