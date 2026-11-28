"""
PredictX - Model Inference Engine
Handles single-sample and batch predictions using the serialized ML pipeline.
Outputs probability, binary prediction, confidence, and status indicators.
"""

import sys
from pathlib import Path
from typing import Dict, Any, List, Union
import numpy as np
import pandas as pd

# Add project root to sys.path
current_file = Path(__file__).resolve()
project_root = current_file.parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from config.config import TARGET_COLUMN
from src.models.model_utils import load_model_artifact
from utils.helpers import logger


class PredictXInferenceEngine:
    """
    Production inference engine for PredictX.
    Loads and caches the serialized model pipeline and metadata.
    """

    def __init__(self):
        self.pipeline, self.metadata = load_model_artifact()
        self.threshold = float(self.metadata.get("optimal_threshold", 0.50))
        self.model_name = self.metadata.get("model_name", "PredictX Model")
        logger.info(f"Initialized PredictXInferenceEngine using '{self.model_name}' (Threshold: {self.threshold:.2f})")

    def predict_single(self, input_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Runs inference on a single machine record.

        Args:
            input_dict: Dictionary containing machine parameters:
                - machine_type: 'L', 'M', or 'H'
                - air_temperature: float (Kelvin)
                - process_temperature: float (Kelvin)
                - rotational_speed: float (RPM)
                - torque: float (Nm)
                - tool_wear: float (minutes)

        Returns:
            Dictionary containing prediction results.
        """
        # Build 1-row DataFrame
        df_row = pd.DataFrame([input_dict])

        # Model pipeline handles physics feature engineering, scaling, and one-hot encoding internally
        proba_array = self.pipeline.predict_proba(df_row)[0]
        prob_fail = float(proba_array[1])
        prob_normal = float(proba_array[0])

        is_failure = int(prob_fail >= self.threshold)
        status = "CRITICAL / FAILURE DETECTED" if is_failure == 1 else "NORMAL OPERATING STATE"

        confidence = float(prob_fail if is_failure else prob_normal)

        return {
            "prediction": is_failure,
            "failure_probability": round(prob_fail, 4),
            "normal_probability": round(prob_normal, 4),
            "confidence": round(confidence, 4),
            "machine_status": status,
            "decision_threshold": self.threshold,
            "model_used": self.model_name,
            "input_parameters": input_dict,
        }

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Runs inference on a batch DataFrame of machine observations.

        Args:
            df: DataFrame containing input features.

        Returns:
            DataFrame augmented with failure_probability and predicted_failure columns.
        """
        leakage_cols = ["udi", "product_id", TARGET_COLUMN, "twf", "hdf", "pwf", "osf", "rnf"]
        clean_cols = [c for c in df.columns if c not in leakage_cols]

        df_input = df[clean_cols].copy()
        proba_matrix = self.pipeline.predict_proba(df_input)

        results_df = df.copy()
        results_df["failure_probability"] = np.round(proba_matrix[:, 1], 4)
        results_df["predicted_failure"] = (results_df["failure_probability"] >= self.threshold).astype(int)
        results_df["machine_status"] = results_df["predicted_failure"].map(
            {0: "NORMAL", 1: "FAILURE RISK"}
        )

        return results_df


# Module-level singleton instance
_engine_instance = None

def get_inference_engine() -> PredictXInferenceEngine:
    """Returns singleton inference engine instance."""
    global _engine_instance
    if _engine_instance is None:
        _engine_instance = PredictXInferenceEngine()
    return _engine_instance


if __name__ == "__main__":
    engine = get_inference_engine()
    test_normal = {
        "machine_type": "M",
        "air_temperature": 298.1,
        "process_temperature": 308.6,
        "rotational_speed": 1551.0,
        "torque": 42.8,
        "tool_wear": 0.0,
    }
    result = engine.predict_single(test_normal)
    print("Normal test prediction:", result)

    test_failure = {
        "machine_type": "L",
        "air_temperature": 302.0,
        "process_temperature": 310.0,
        "rotational_speed": 1200.0,
        "torque": 75.0,
        "tool_wear": 220.0,
    }
    result_fail = engine.predict_single(test_failure)
    print("Failure test prediction:", result_fail)
