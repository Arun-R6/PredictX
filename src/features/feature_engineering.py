"""
PredictX - Feature Engineering Module
Calculates domain-specific, physics-informed industrial features
and provides scikit-learn compatible transformation pipelines.
"""

import sys
import math
from pathlib import Path
from typing import List, Tuple, Optional
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

# Add project root to sys.path
current_file = Path(__file__).resolve()
project_root = current_file.parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from config.config import (
    STANDARDIZED_FEATURES,
    ENGINEERED_FEATURES,
    CATEGORICAL_COLUMNS,
    TARGET_COLUMN,
    FAILURE_MODES,
)
from utils.helpers import logger


class PhysicsFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Scikit-learn compatible transformer that computes physics-informed features:
    1. Temperature Difference: process_temperature - air_temperature (K)
    2. Mechanical Power: Torque * (2 * pi * rotational_speed / 60) (W)
    3. Overstrain Indicator: tool_wear * torque (min * Nm)
    4. Temperature Ratio: process_temperature / air_temperature
    5. Torque to Speed Ratio: torque / rotational_speed
    6. Tool Wear Rate Normalized: tool_wear / 240.0
    """

    def __init__(self):
        pass

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # 1. Temperature Difference
        if "process_temperature" in df.columns and "air_temperature" in df.columns:
            df["temp_difference"] = df["process_temperature"] - df["air_temperature"]
            df["temp_ratio"] = df["process_temperature"] / df["air_temperature"].replace(0, np.nan)
        else:
            df["temp_difference"] = 0.0
            df["temp_ratio"] = 1.0

        # 2. Mechanical Power (Watts)
        # Power = Torque (Nm) * omega (rad/s) where omega = 2 * pi * RPM / 60
        if "torque" in df.columns and "rotational_speed" in df.columns:
            omega = (2 * math.pi * df["rotational_speed"]) / 60.0
            df["mechanical_power"] = df["torque"] * omega
            df["torque_speed_ratio"] = df["torque"] / df["rotational_speed"].replace(0, np.nan)
        else:
            df["mechanical_power"] = 0.0
            df["torque_speed_ratio"] = 0.0

        # 3. Overstrain Indicator
        if "tool_wear" in df.columns and "torque" in df.columns:
            df["overstrain_indicator"] = df["tool_wear"] * df["torque"]
        else:
            df["overstrain_indicator"] = 0.0

        # 4. Normalized Tool Wear Rate
        if "tool_wear" in df.columns:
            df["wear_rate_norm"] = df["tool_wear"] / 240.0
        else:
            df["wear_rate_norm"] = 0.0

        # Fill any division by zero / nan
        for feat in ENGINEERED_FEATURES:
            if feat in df.columns:
                df[feat] = df[feat].fillna(0.0)

        return df


def build_preprocessor_pipeline() -> Tuple[ColumnTransformer, List[str]]:
    """
    Constructs a ColumnTransformer that handles:
    - Numeric features: StandardScaler
    - Categorical feature ('machine_type'): OneHotEncoder

    Returns:
        Tuple of (ColumnTransformer preprocessor, list of input feature names)
    """
    all_numeric = STANDARDIZED_FEATURES + ENGINEERED_FEATURES
    categorical = ["machine_type"]

    numeric_transformer = Pipeline(steps=[
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, all_numeric),
            ("cat", categorical_transformer, categorical),
        ],
        remainder="drop",
    )

    return preprocessor, all_numeric + categorical


def extract_features_and_target(
    df: pd.DataFrame, include_target: bool = True
) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    """
    Extracts features for modeling, strictly excluding identifier columns
    and failure-mode target flags to prevent target leakage.

    Args:
        df: Input DataFrame.
        include_target: If True, returns target Series 'machine_failure'.

    Returns:
        Tuple of (X_features, y_target or None)
    """
    # Columns to drop to guarantee zero target leakage
    leakage_and_id_cols = ["udi", "product_id", TARGET_COLUMN] + FAILURE_MODES

    feature_cols = [c for c in df.columns if c not in leakage_and_id_cols]
    X = df[feature_cols].copy()

    # Apply physics feature engineering
    fe = PhysicsFeatureEngineer()
    X_fe = fe.transform(X)

    y = None
    if include_target and TARGET_COLUMN in df.columns:
        y = df[TARGET_COLUMN].copy()

    return X_fe, y


if __name__ == "__main__":
    from src.data.preprocessing import load_processed_data

    df = load_processed_data()
    X, y = extract_features_and_target(df)
    print("Engineered features sample:")
    print(X.head(3))
    print(f"X shape: {X.shape}, y distribution:\n{y.value_counts(normalize=True)}")
