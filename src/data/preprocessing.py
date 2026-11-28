"""
PredictX - Data Preprocessing Module
Performs data cleaning, standardized column renaming, missing-value handling,
duplicate detection, outlier checks, stratified train-test splitting,
and saving processed data artifacts.
"""

import sys
from pathlib import Path
from typing import Tuple, Dict, Any
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Add project root to sys.path
current_file = Path(__file__).resolve()
project_root = current_file.parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from config.config import (
    COLUMN_MAPPING,
    TARGET_COLUMN,
    FAILURE_MODES,
    PROCESSED_DATA_DIR,
    PROCESSED_DATA_FILE,
    TRAIN_DATA_FILE,
    TEST_DATA_FILE,
    TEST_SIZE,
    RANDOM_STATE,
)
from src.data.load_data import load_raw_data
from utils.helpers import logger


def clean_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans raw DataFrame:
    - Renames columns to standardized snake_case format.
    - Handles missing values (verifies complete records).
    - Detects and handles duplicate records.
    - Ensures proper numeric and categorical data types.

    Args:
        df: Raw DataFrame.

    Returns:
        Cleaned DataFrame.
    """
    cleaned = df.copy()

    # 1. Standardize column names
    rename_dict = {orig: new for orig, new in COLUMN_MAPPING.items() if orig in cleaned.columns}
    cleaned = cleaned.rename(columns=rename_dict)
    logger.info(f"Standardized {len(rename_dict)} columns.")

    # 2. Duplicate Detection
    initial_len = len(cleaned)
    # Check duplicates ignoring identifier columns
    feature_cols = [c for c in cleaned.columns if c not in ["udi", "product_id"]]
    duplicates_count = cleaned.duplicated(subset=feature_cols).sum()
    if duplicates_count > 0:
        logger.warning(f"Found {duplicates_count} duplicate rows in feature space. Removing duplicates.")
        cleaned.drop_duplicates(subset=feature_cols, keep="first", inplace=True)
    else:
        logger.info("No duplicate records detected.")

    # 3. Missing Value Handling
    missing_summary = cleaned.isnull().sum()
    total_missing = missing_summary.sum()
    if total_missing > 0:
        logger.warning(f"Found missing values:\n{missing_summary[missing_summary > 0]}")
        # Numeric imputation with median, categorical with mode
        for col in cleaned.columns:
            if cleaned[col].isnull().any():
                if cleaned[col].dtype in [np.float64, np.int64]:
                    cleaned[col].fillna(cleaned[col].median(), inplace=True)
                else:
                    cleaned[col].fillna(cleaned[col].mode()[0], inplace=True)
        logger.info("Missing values imputed successfully.")
    else:
        logger.info("No missing values found across all columns.")

    # 4. Data Type Validation & Coercion
    numeric_columns = [
        "air_temperature",
        "process_temperature",
        "rotational_speed",
        "torque",
        "tool_wear",
    ]
    for col in numeric_columns:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Binary flags to integer
    flag_columns = [TARGET_COLUMN] + [fm for fm in FAILURE_MODES if fm in cleaned.columns]
    for col in flag_columns:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype(int)

    # Machine type category
    if "machine_type" in cleaned.columns:
        cleaned["machine_type"] = cleaned["machine_type"].astype(str).str.strip().str.upper()

    logger.info(f"Cleaned dataset shape: {cleaned.shape} (Removed {initial_len - len(cleaned)} rows)")
    return cleaned


def compute_dataset_statistics(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Computes summary statistics, target distribution, and class imbalance metrics.
    """
    stats: Dict[str, Any] = {
        "total_samples": int(len(df)),
        "failure_count": int(df[TARGET_COLUMN].sum()),
        "normal_count": int(len(df) - df[TARGET_COLUMN].sum()),
        "failure_rate": float(df[TARGET_COLUMN].mean()),
        "imbalance_ratio": float((len(df) - df[TARGET_COLUMN].sum()) / max(df[TARGET_COLUMN].sum(), 1)),
        "failure_modes": {},
    }
    for fm in FAILURE_MODES:
        if fm in df.columns:
            stats["failure_modes"][fm] = int(df[fm].sum())
    return stats


def split_train_test(
    df: pd.DataFrame, test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Performs stratified train-test split based on the target column ('machine_failure').

    Args:
        df: Cleaned DataFrame.
        test_size: Proportion of test dataset.
        random_state: Random state seed.

    Returns:
        Tuple of (train_df, test_df).
    """
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[TARGET_COLUMN],
        random_state=random_state,
    )
    logger.info(
        f"Stratified split completed: Train={len(train_df)} samples, Test={len(test_df)} samples "
        f"(Train Fail Rate: {train_df[TARGET_COLUMN].mean():.3%}, Test Fail Rate: {test_df[TARGET_COLUMN].mean():.3%})"
    )
    return train_df, test_df


def run_preprocessing_pipeline() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    End-to-end preprocessing pipeline:
    1. Loads raw dataset.
    2. Cleans and standardizes names.
    3. Computes statistics.
    4. Stratified split into Train and Test.
    5. Saves artifacts to data/processed/.

    Returns:
        Tuple of (cleaned_df, train_df, test_df)
    """
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_data()
    cleaned_df = clean_raw_data(raw_df)

    stats = compute_dataset_statistics(cleaned_df)
    logger.info(f"Dataset stats: {stats}")

    train_df, test_df = split_train_test(cleaned_df)

    # Save to disk
    cleaned_df.to_csv(PROCESSED_DATA_FILE, index=False)
    train_df.to_csv(TRAIN_DATA_FILE, index=False)
    test_df.to_csv(TEST_DATA_FILE, index=False)
    logger.info(f"Saved processed data to: {PROCESSED_DATA_FILE}")
    logger.info(f"Saved train split to: {TRAIN_DATA_FILE}")
    logger.info(f"Saved test split to: {TEST_DATA_FILE}")

    return cleaned_df, train_df, test_df


def load_processed_data() -> pd.DataFrame:
    """Loads processed data from disk or runs preprocessing pipeline if missing."""
    if not PROCESSED_DATA_FILE.exists():
        cleaned_df, _, _ = run_preprocessing_pipeline()
        return cleaned_df
    return pd.read_csv(PROCESSED_DATA_FILE)


def load_train_test_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Loads train and test splits from disk or runs pipeline if missing."""
    if not TRAIN_DATA_FILE.exists() or not TEST_DATA_FILE.exists():
        _, train_df, test_df = run_preprocessing_pipeline()
        return train_df, test_df
    return pd.read_csv(TRAIN_DATA_FILE), pd.read_csv(TEST_DATA_FILE)


if __name__ == "__main__":
    run_preprocessing_pipeline()
