"""
PredictX - Data Ingestion Module
Handles automated downloading, verification, schema validation, and loading
of the AI4I 2020 Predictive Maintenance Dataset from the UCI Machine Learning Repository.
"""

import os
import sys
import zipfile
import urllib.request
import urllib.error
from pathlib import Path
from typing import Optional
import pandas as pd

# Add project root to sys.path if not present
current_file = Path(__file__).resolve()
project_root = current_file.parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from config.config import (
    DATASET_URL,
    RAW_DATA_DIR,
    RAW_DATA_FILE,
    NUMERICAL_COLUMNS,
    CATEGORICAL_COLUMNS,
    TARGET_COLUMN,
    FAILURE_MODES,
)
from utils.helpers import logger


def download_dataset(force_download: bool = False) -> Path:
    """
    Downloads the AI4I 2020 Predictive Maintenance Dataset from UCI repository.
    Extracts the zip archive and places 'ai4i2020.csv' into 'data/raw/'.

    Args:
        force_download: If True, re-downloads even if the file already exists.

    Returns:
        Path to the downloaded raw CSV file.

    Raises:
        RuntimeError: If download fails and file is not present.
    """
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    if RAW_DATA_FILE.exists() and not force_download:
        logger.info(f"Dataset already exists at: {RAW_DATA_FILE}")
        return RAW_DATA_FILE

    zip_path = RAW_DATA_DIR / "ai4i2020.zip"
    logger.info(f"Downloading dataset from UCI repository: {DATASET_URL}")

    try:
        req = urllib.request.Request(
            DATASET_URL,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) PredictX/1.0"}
        )
        with urllib.request.urlopen(req, timeout=30) as response, open(zip_path, "wb") as out_file:
            out_file.write(response.read())
        logger.info(f"Downloaded zip archive to {zip_path}")

        # Extract archive
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            csv_candidates = [f for f in zip_ref.namelist() if f.endswith(".csv")]
            if not csv_candidates:
                raise ValueError("No CSV file found in downloaded zip archive.")
            target_name = csv_candidates[0]
            zip_ref.extract(target_name, RAW_DATA_DIR)
            extracted_path = RAW_DATA_DIR / target_name
            if extracted_path != RAW_DATA_FILE:
                if RAW_DATA_FILE.exists():
                    os.remove(RAW_DATA_FILE)
                extracted_path.rename(RAW_DATA_FILE)

        # Cleanup temporary zip
        if zip_path.exists():
            os.remove(zip_path)

        logger.info(f"Successfully extracted dataset to: {RAW_DATA_FILE}")
        return RAW_DATA_FILE

    except Exception as e:
        logger.error(f"Failed to download dataset automatically: {e}")
        # Provide manual fallback instructions as required by prompt
        instructions = (
            "\n" + "=" * 70 + "\n"
            "MANUAL DATASET INGESTION INSTRUCTIONS:\n"
            f"1. Download the dataset zip manually from: {DATASET_URL}\n"
            f"   or visit: https://archive.ics.uci.edu/dataset/601/ai4i\n"
            f"2. Extract the CSV file and rename it to 'ai4i2020.csv'\n"
            f"3. Place the file into: {RAW_DATA_FILE.resolve()}\n"
            + "=" * 70
        )
        logger.warning(instructions)
        if not RAW_DATA_FILE.exists():
            raise RuntimeError(f"Dataset download failed and raw file not found. {instructions}") from e
        return RAW_DATA_FILE


def load_raw_data(data_path: Optional[Path] = None) -> pd.DataFrame:
    """
    Loads the raw dataset into a Pandas DataFrame.
    Automatically triggers download if file does not exist.

    Args:
        data_path: Optional custom path to raw dataset.

    Returns:
        pd.DataFrame containing the raw records.
    """
    path = data_path or RAW_DATA_FILE
    if not path.exists():
        logger.info(f"Raw data file not found at {path}. Triggering download...")
        download_dataset()

    df = pd.read_csv(path)
    logger.info(f"Loaded raw dataset with shape: {df.shape}")
    validate_raw_schema(df)
    return df


def validate_raw_schema(df: pd.DataFrame) -> bool:
    """
    Validates that all essential columns exist in the raw dataframe.

    Args:
        df: DataFrame to validate.

    Returns:
        True if valid.

    Raises:
        ValueError: If mandatory columns are missing.
    """
    expected_cols = [
        "UDI",
        "Product ID",
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Machine failure",
    ]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Raw dataset is missing expected columns: {missing}")
    logger.info("Raw dataset schema validation passed.")
    return True


if __name__ == "__main__":
    df = load_raw_data()
    print("Dataset preview:")
    print(df.head(3))
