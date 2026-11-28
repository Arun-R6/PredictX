"""
PredictX - Configuration Module
Centralized configuration management for file paths, features, ML hyperparameters,
risk thresholds, and industrial operational rules.
"""

from pathlib import Path

# Base Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
TESTS_DIR = PROJECT_ROOT / "tests"

# File Paths
DATASET_URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
RAW_DATA_FILE = RAW_DATA_DIR / "ai4i2020.csv"
PROCESSED_DATA_FILE = PROCESSED_DATA_DIR / "processed_data.csv"
TRAIN_DATA_FILE = PROCESSED_DATA_DIR / "train_data.csv"
TEST_DATA_FILE = PROCESSED_DATA_DIR / "test_data.csv"
MODEL_FILE = MODELS_DIR / "predictive_maintenance_model.pkl"
MODEL_METADATA_FILE = MODELS_DIR / "model_metadata.json"
MODEL_PERFORMANCE_FILE = REPORTS_DIR / "model_performance.json"
DATABASE_FILE = DATA_DIR / "predictx.db"

# Dataset Column Definitions
ID_COLUMNS = ["UDI", "Product ID"]
CATEGORICAL_COLUMNS = ["Type"]
NUMERICAL_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

# Standardized column names for code friendliness
COLUMN_MAPPING = {
    "UDI": "udi",
    "Product ID": "product_id",
    "Type": "machine_type",
    "Air temperature [K]": "air_temperature",
    "Process temperature [K]": "process_temperature",
    "Rotational speed [rpm]": "rotational_speed",
    "Torque [Nm]": "torque",
    "Tool wear [min]": "tool_wear",
    "Machine failure": "machine_failure",
    "TWF": "twf",
    "HDF": "hdf",
    "PWF": "pwf",
    "OSF": "osf",
    "RNF": "rnf",
}

STANDARDIZED_FEATURES = [
    "air_temperature",
    "process_temperature",
    "rotational_speed",
    "torque",
    "tool_wear",
]

# Failure Mode Columns (Must NEVER be used as input features to prevent target leakage!)
FAILURE_MODES = ["twf", "hdf", "pwf", "osf", "rnf"]
TARGET_COLUMN = "machine_failure"

# Engineered Features
ENGINEERED_FEATURES = [
    "temp_difference",       # Process Temp - Air Temp (K)
    "mechanical_power",      # Torque * (2 * pi * RPM / 60) in Watts
    "overstrain_indicator",  # Tool Wear * Torque
    "temp_ratio",            # Process Temp / Air Temp
    "torque_speed_ratio",    # Torque / Rotational Speed
    "wear_rate_norm",        # Normalized tool wear
]

# Machine Learning Training Parameters
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Risk Thresholds (Configurable)
RISK_THRESHOLDS = {
    "low": 0.20,       # prob < 0.20 -> LOW RISK
    "medium": 0.50,    # 0.20 <= prob < 0.50 -> MEDIUM RISK
    "high": 0.75,      # 0.50 <= prob < 0.75 -> HIGH RISK
    "critical": 1.00,  # prob >= 0.75 -> CRITICAL RISK
}

# Physical Engineering Operational Limits (Documented physics baselines from AI4I dataset)
OPERATIONAL_LIMITS = {
    "air_temp_max": 305.0,        # Kelvin (~32 deg C)
    "process_temp_max": 315.0,    # Kelvin (~42 deg C)
    "min_temp_diff": 8.6,         # Kelvin (heat dissipation threshold)
    "rotational_speed_min": 1380, # rpm (below this + low delta T triggers HDF)
    "rotational_speed_max": 2500, # rpm (excessive speed)
    "torque_max": 65.0,           # Nm (high mechanical stress)
    "torque_min": 10.0,           # Nm
    "tool_wear_warning": 180,     # minutes
    "tool_wear_critical": 210,    # minutes (failure regime 200-240 min)
    "power_min": 3500.0,          # Watts (underload stall limit)
    "power_max": 9000.0,          # Watts (overload trip limit)
    "overstrain_h_limit": 11000,  # OSF limit for High variant (Tool Wear * Torque)
    "overstrain_m_limit": 12000,  # OSF limit for Medium variant
    "overstrain_l_limit": 13000,  # OSF limit for Low variant
}
