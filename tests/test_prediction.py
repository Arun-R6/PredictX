"""
Unit tests for model loading, prediction generation, and threshold evaluation.
"""

import sys
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

# Add project root to sys.path
current_file = Path(__file__).resolve()
project_root = current_file.parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from config.config import MODEL_FILE, MODEL_METADATA_FILE
from src.models.model_utils import load_model_artifact
from src.models.predict import get_inference_engine


def test_model_artifact_exists():
    assert MODEL_FILE.exists(), f"Model file missing at {MODEL_FILE}"
    assert MODEL_METADATA_FILE.exists(), f"Metadata file missing at {MODEL_METADATA_FILE}"


def test_model_loading():
    pipeline, metadata = load_model_artifact()
    assert pipeline is not None
    assert "optimal_threshold" in metadata
    assert "model_name" in metadata
    assert "test_metrics" in metadata


def test_single_prediction_normal():
    engine = get_inference_engine()
    normal_input = {
        "machine_type": "M",
        "air_temperature": 298.1,
        "process_temperature": 308.6,
        "rotational_speed": 1551.0,
        "torque": 42.8,
        "tool_wear": 0.0,
    }
    res = engine.predict_single(normal_input)
    assert "failure_probability" in res
    assert "machine_status" in res
    assert 0.0 <= res["failure_probability"] <= 1.0
    assert res["prediction"] == 0  # Should be predicted normal


def test_single_prediction_failure():
    engine = get_inference_engine()
    # High wear and extreme torque -> high probability of failure
    failure_input = {
        "machine_type": "L",
        "air_temperature": 303.0,
        "process_temperature": 310.0,
        "rotational_speed": 1200.0,
        "torque": 78.0,
        "tool_wear": 230.0,
    }
    res = engine.predict_single(failure_input)
    assert 0.0 <= res["failure_probability"] <= 1.0
    assert res["failure_probability"] > 0.50
    assert res["prediction"] == 1


def test_batch_prediction():
    engine = get_inference_engine()
    df_sample = pd.DataFrame([
        {
            "machine_type": "M",
            "air_temperature": 298.1,
            "process_temperature": 308.6,
            "rotational_speed": 1551.0,
            "torque": 42.8,
            "tool_wear": 0.0,
        },
        {
            "machine_type": "L",
            "air_temperature": 302.0,
            "process_temperature": 310.0,
            "rotational_speed": 1250.0,
            "torque": 75.0,
            "tool_wear": 220.0,
        },
    ])
    result_df = engine.predict_batch(df_sample)
    assert "failure_probability" in result_df.columns
    assert "predicted_failure" in result_df.columns
    assert len(result_df) == 2
