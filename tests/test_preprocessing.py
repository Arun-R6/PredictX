"""
Unit tests for data preprocessing and feature engineering.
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

from config.config import PROCESSED_DATA_FILE, TARGET_COLUMN, FAILURE_MODES
from src.data.preprocessing import clean_raw_data, split_train_test, compute_dataset_statistics
from src.features.feature_engineering import PhysicsFeatureEngineer, extract_features_and_target


@pytest.fixture
def sample_raw_df():
    """Generates a synthetic sample raw DataFrame matching AI4I schema."""
    return pd.DataFrame({
        "UDI": [1, 2, 3, 4, 5],
        "Product ID": ["M14860", "L47181", "L47182", "L47183", "M14861"],
        "Type": ["M", "L", "L", "L", "M"],
        "Air temperature [K]": [298.1, 298.2, 298.1, 298.2, 298.2],
        "Process temperature [K]": [308.6, 308.7, 308.5, 308.6, 308.7],
        "Rotational speed [rpm]": [1551.0, 1408.0, 1498.0, 1433.0, 1408.0],
        "Torque [Nm]": [42.8, 46.3, 49.4, 39.5, 40.0],
        "Tool wear [min]": [0.0, 3.0, 5.0, 7.0, 0.0],
        "Machine failure": [0, 0, 0, 0, 1],
        "TWF": [0, 0, 0, 0, 0],
        "HDF": [0, 0, 0, 0, 0],
        "PWF": [0, 0, 0, 0, 0],
        "OSF": [0, 0, 0, 0, 1],
        "RNF": [0, 0, 0, 0, 0],
    })


def test_clean_raw_data(sample_raw_df):
    cleaned = clean_raw_data(sample_raw_df)
    # Check column names standardized
    assert "machine_type" in cleaned.columns
    assert "air_temperature" in cleaned.columns
    assert "torque" in cleaned.columns
    assert "machine_failure" in cleaned.columns
    # Verify no nulls
    assert cleaned.isnull().sum().sum() == 0


def test_physics_feature_engineer(sample_raw_df):
    cleaned = clean_raw_data(sample_raw_df)
    fe = PhysicsFeatureEngineer()
    trans = fe.transform(cleaned)

    # Check that physics features are computed
    assert "temp_difference" in trans.columns
    assert "mechanical_power" in trans.columns
    assert "overstrain_indicator" in trans.columns
    assert "temp_ratio" in trans.columns

    # Verify temp difference = process - air
    expected_diff = trans["process_temperature"] - trans["air_temperature"]
    np.testing.assert_allclose(trans["temp_difference"], expected_diff)

    # Verify mechanical power calculation
    omega = (2 * np.pi * trans["rotational_speed"]) / 60.0
    expected_power = trans["torque"] * omega
    np.testing.assert_allclose(trans["mechanical_power"], expected_power)


def test_zero_target_leakage(sample_raw_df):
    cleaned = clean_raw_data(sample_raw_df)
    X, y = extract_features_and_target(cleaned)

    # None of the failure modes or targets must exist in feature matrix X
    for col in [TARGET_COLUMN] + FAILURE_MODES + ["udi", "product_id"]:
        assert col not in X.columns, f"Target leakage detected! Feature '{col}' present in X."
