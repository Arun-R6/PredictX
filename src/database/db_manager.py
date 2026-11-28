"""
PredictX - Database Persistence Module (SQLite)
Manages relational storage of prediction telemetry, risk scores, maintenance recommendations,
and model versioning metadata. Provides search, filtering, and CSV export capabilities.
"""

import sys
import sqlite3
import json
from pathlib import Path
from typing import Dict, Any, List, Optional
import pandas as pd

# Add project root to sys.path
current_file = Path(__file__).resolve()
project_root = current_file.parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from config.config import DATABASE_FILE, DATA_DIR
from utils.helpers import logger


class DatabaseManager:
    """
    SQLite Database Manager for PredictX industrial telemetry and audit history.
    """

    def __init__(self, db_path: Path = DATABASE_FILE):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        """Creates connection with row factory enabled."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        """Initializes tables if they do not exist."""
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Prediction history table
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    machine_id TEXT NOT NULL,
                    machine_type TEXT NOT NULL,
                    air_temperature REAL NOT NULL,
                    process_temperature REAL NOT NULL,
                    rotational_speed REAL NOT NULL,
                    torque REAL NOT NULL,
                    tool_wear REAL NOT NULL,
                    predicted_failure INTEGER NOT NULL,
                    failure_probability REAL NOT NULL,
                    health_index REAL NOT NULL,
                    risk_category TEXT NOT NULL,
                    primary_fault TEXT,
                    recommendations TEXT,
                    model_version TEXT
                )
                """
            )

            # Model metadata table
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS models (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT NOT NULL,
                    algorithm TEXT NOT NULL,
                    trained_on DATETIME NOT NULL,
                    accuracy REAL,
                    recall REAL,
                    precision REAL,
                    f1_score REAL,
                    roc_auc REAL,
                    pr_auc REAL,
                    optimal_threshold REAL,
                    is_active INTEGER DEFAULT 1
                )
                """
            )
            conn.commit()
        logger.info(f"Database initialized at: {self.db_path}")

    def insert_prediction(
        self,
        machine_params: Dict[str, Any],
        prediction_result: Dict[str, Any],
        risk_data: Dict[str, Any],
        fault_data: Dict[str, Any],
        recommendations: List[Dict[str, Any]],
        machine_id: str = "MAC-001",
    ) -> int:
        """
        Inserts an inference record into the predictions table.

        Returns:
            The primary key ID of the inserted record.
        """
        recs_json = json.dumps([r.get("action", "") for r in recommendations])
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO predictions (
                    machine_id, machine_type, air_temperature, process_temperature,
                    rotational_speed, torque, tool_wear, predicted_failure,
                    failure_probability, health_index, risk_category,
                    primary_fault, recommendations, model_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    machine_id,
                    machine_params.get("machine_type", "L"),
                    float(machine_params.get("air_temperature", 300.0)),
                    float(machine_params.get("process_temperature", 310.0)),
                    float(machine_params.get("rotational_speed", 1500.0)),
                    float(machine_params.get("torque", 40.0)),
                    float(machine_params.get("tool_wear", 0.0)),
                    int(prediction_result.get("prediction", 0)),
                    float(prediction_result.get("failure_probability", 0.0)),
                    float(risk_data.get("health_index", 100.0)),
                    risk_data.get("risk_category", "LOW RISK"),
                    fault_data.get("primary_fault", "NONE"),
                    recs_json,
                    prediction_result.get("model_used", "PredictX"),
                ),
            )
            conn.commit()
            record_id = cursor.lastrowid
        return record_id

    def get_predictions(
        self,
        limit: int = 100,
        risk_filter: Optional[str] = None,
        search_query: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Retrieves prediction history with optional filtering and search.
        """
        query = "SELECT * FROM predictions WHERE 1=1"
        params: List[Any] = []

        if risk_filter and risk_filter != "ALL":
            query += " AND risk_category = ?"
            params.append(risk_filter)

        if search_query:
            query += " AND (machine_id LIKE ? OR primary_fault LIKE ? OR recommendations LIKE ?)"
            term = f"%{search_query}%"
            params.extend([term, term, term])

        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)

        with self._get_connection() as conn:
            df = pd.read_sql_query(query, conn, params=params)
        return df

    def get_prediction_summary_stats(self) -> Dict[str, Any]:
        """
        Computes summary statistics for all historical predictions stored.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM predictions")
            total = cursor.fetchone()[0]

            if total == 0:
                return {
                    "total_predictions": 0,
                    "normal_count": 0,
                    "failure_risk_count": 0,
                    "low_risk_count": 0,
                    "medium_risk_count": 0,
                    "high_risk_count": 0,
                    "critical_risk_count": 0,
                    "avg_health_index": 100.0,
                    "avg_failure_prob": 0.0,
                }

            cursor.execute("SELECT COUNT(*) FROM predictions WHERE predicted_failure = 0")
            normal = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(*) FROM predictions WHERE predicted_failure = 1")
            fails = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(*) FROM predictions WHERE risk_category = 'LOW RISK'")
            low = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(*) FROM predictions WHERE risk_category = 'MEDIUM RISK'")
            med = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(*) FROM predictions WHERE risk_category = 'HIGH RISK'")
            high = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(*) FROM predictions WHERE risk_category = 'CRITICAL RISK'")
            crit = cursor.fetchone()[0]

            cursor.execute("SELECT AVG(health_index), AVG(failure_probability) FROM predictions")
            avg_health, avg_prob = cursor.fetchone()

        return {
            "total_predictions": total,
            "normal_count": normal,
            "failure_risk_count": fails,
            "low_risk_count": low,
            "medium_risk_count": med,
            "high_risk_count": high,
            "critical_risk_count": crit,
            "avg_health_index": round(float(avg_health or 100.0), 1),
            "avg_failure_prob": round(float(avg_prob or 0.0), 4),
        }

    def export_to_csv(self, output_path: Optional[Path] = None) -> Path:
        """
        Exports complete predictions table to a CSV file.
        """
        target = output_path or (DATA_DIR / "prediction_history_export.csv")
        df = self.get_predictions(limit=100000)
        df.to_csv(target, index=False)
        logger.info(f"Exported {len(df)} records to {target}")
        return target

    def clear_history(self) -> None:
        """Clears all records in the predictions table."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM predictions")
            conn.commit()
        logger.info("Cleared prediction history table.")


# Singleton instance
_db_instance = None

def get_database_manager() -> DatabaseManager:
    """Returns singleton DatabaseManager instance."""
    global _db_instance
    if _db_instance is None:
        _db_instance = DatabaseManager()
    return _db_instance


if __name__ == "__main__":
    db = get_database_manager()
    print("Database summary stats:", db.get_prediction_summary_stats())
