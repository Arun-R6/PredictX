"""
Unit tests for fault detection, risk assessment, prescriptive recommendations, and database operations.
"""

import sys
from pathlib import Path
import pytest
import pandas as pd

# Add project root to sys.path
current_file = Path(__file__).resolve()
project_root = current_file.parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.intelligence.fault_detection import FaultDetector
from src.intelligence.risk_assessment import RiskAssessmentEngine
from src.intelligence.maintenance_recommendations import MaintenanceRecommendationEngine
from src.database.db_manager import DatabaseManager


def test_fault_detector_normal():
    detector = FaultDetector()
    normal_params = {
        "machine_type": "M",
        "air_temperature": 298.1,
        "process_temperature": 308.6,
        "rotational_speed": 1551.0,
        "torque": 42.8,
        "tool_wear": 10.0,
    }
    analysis = detector.analyze_telemetry(normal_params)
    assert analysis["primary_fault"] == "NONE"
    assert len(analysis["detected_anomalies"]) == 0


def test_fault_detector_heat_dissipation():
    detector = FaultDetector()
    # Delta T = 305 - 300 = 5 K (< 8.6 K) and RPM = 1200 (< 1380 rpm) -> HDF trigger
    hdf_params = {
        "machine_type": "L",
        "air_temperature": 300.0,
        "process_temperature": 305.0,
        "rotational_speed": 1200.0,
        "torque": 40.0,
        "tool_wear": 20.0,
    }
    analysis = detector.analyze_telemetry(hdf_params)
    assert analysis["failure_mode_risks"]["HDF"]["active"] is True
    assert analysis["failure_mode_risks"]["HDF"]["severity"] == "CRITICAL"


def test_fault_detector_tool_wear():
    detector = FaultDetector()
    # Tool wear = 225 min (>= 210 min critical) -> TWF trigger
    twf_params = {
        "machine_type": "L",
        "air_temperature": 298.0,
        "process_temperature": 308.0,
        "rotational_speed": 1500.0,
        "torque": 40.0,
        "tool_wear": 225.0,
    }
    analysis = detector.analyze_telemetry(twf_params)
    assert analysis["failure_mode_risks"]["TWF"]["active"] is True
    assert analysis["failure_mode_risks"]["TWF"]["severity"] == "CRITICAL"


def test_risk_assessment_categories():
    risk_engine = RiskAssessmentEngine()
    detector = FaultDetector()

    # Low risk scenario
    normal_params = {
        "machine_type": "M",
        "air_temperature": 298.1,
        "process_temperature": 308.6,
        "rotational_speed": 1551.0,
        "torque": 42.8,
        "tool_wear": 10.0,
    }
    fault_norm = detector.analyze_telemetry(normal_params)
    risk_norm = risk_engine.assess_risk(0.02, fault_norm, normal_params)
    assert risk_norm["risk_category"] == "LOW RISK"
    assert risk_norm["health_index"] >= 80.0

    # Critical risk scenario
    crit_params = {
        "machine_type": "L",
        "air_temperature": 300.0,
        "process_temperature": 305.0,
        "rotational_speed": 1200.0,
        "torque": 75.0,
        "tool_wear": 225.0,
    }
    fault_crit = detector.analyze_telemetry(crit_params)
    risk_crit = risk_engine.assess_risk(0.92, fault_crit, crit_params)
    assert risk_crit["risk_category"] == "CRITICAL RISK"
    assert risk_crit["health_index"] < 40.0


def test_maintenance_recommendations():
    rec_engine = MaintenanceRecommendationEngine()
    risk_engine = RiskAssessmentEngine()
    detector = FaultDetector()

    params = {
        "machine_type": "L",
        "air_temperature": 298.0,
        "process_temperature": 308.0,
        "rotational_speed": 1500.0,
        "torque": 40.0,
        "tool_wear": 225.0,
    }
    fault = detector.analyze_telemetry(params)
    risk = risk_engine.assess_risk(0.85, fault, params)
    recs = rec_engine.generate_recommendations(risk, fault, params)

    assert len(recs) > 0
    # Must contain tool wear action
    assert any("tool" in r["action"].lower() or "cutting" in r["detected_problem"].lower() for r in recs)


def test_sqlite_db_roundtrip(tmp_path):
    test_db_file = tmp_path / "test_predictx.db"
    db = DatabaseManager(db_path=test_db_file)

    params = {
        "machine_type": "M",
        "air_temperature": 298.1,
        "process_temperature": 308.6,
        "rotational_speed": 1551.0,
        "torque": 42.8,
        "tool_wear": 15.0,
    }
    pred_res = {"prediction": 0, "failure_probability": 0.05, "model_used": "XGBoost"}
    risk_res = {"health_index": 95.0, "risk_category": "LOW RISK"}
    fault_res = {"primary_fault": "NONE"}
    recs = [{"action": "Routine inspection"}]

    row_id = db.insert_prediction(params, pred_res, risk_res, fault_res, recs, machine_id="UNIT-TEST-1")
    assert row_id is not None
    assert row_id >= 1

    records = db.get_predictions(limit=10)
    assert len(records) == 1
    assert records.iloc[0]["machine_id"] == "UNIT-TEST-1"
    assert records.iloc[0]["risk_category"] == "LOW RISK"

    stats = db.get_prediction_summary_stats()
    assert stats["total_predictions"] == 1
    assert stats["low_risk_count"] == 1
