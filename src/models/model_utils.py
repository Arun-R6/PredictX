"""
PredictX - Model Utilities Module
Provides helper functions for model evaluation metrics, PR-AUC calculation,
confusion matrix extraction, and serialization helpers.
"""

import sys
from pathlib import Path
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)
import joblib

# Add project root to sys.path
current_file = Path(__file__).resolve()
project_root = current_file.parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from config.config import MODEL_FILE, MODEL_METADATA_FILE, MODEL_PERFORMANCE_FILE
from utils.helpers import logger, save_json


def compute_comprehensive_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> Dict[str, Any]:
    """
    Computes all standard evaluation metrics for binary classification:
    Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrix.

    Args:
        y_true: Ground truth binary labels.
        y_pred: Predicted binary labels (0 or 1).
        y_prob: Predicted failure probabilities (class 1).

    Returns:
        Dictionary of formatted evaluation metrics.
    """
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    try:
        roc_auc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        roc_auc = 0.5

    try:
        pr_auc = float(average_precision_score(y_true, y_prob))
    except Exception:
        pr_auc = float(np.mean(y_true))

    # Specificity = TN / (TN + FP)
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "specificity": round(specificity, 4),
        "confusion_matrix": {
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        },
    }


def find_optimal_threshold(
    y_true: np.ndarray, y_prob: np.ndarray, metric: str = "f1"
) -> Tuple[float, float]:
    """
    Finds optimal decision threshold on precision-recall curve.

    Args:
        y_true: Ground truth labels.
        y_prob: Probability of positive class.
        metric: Metric to optimize ('f1' or 'balanced').

    Returns:
        Tuple of (optimal_threshold, best_metric_score)
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    # Exclude boundary
    if len(thresholds) == 0:
        return 0.5, 0.0

    f1_scores = np.divide(
        2 * (precisions[:-1] * recalls[:-1]),
        (precisions[:-1] + recalls[:-1]),
        out=np.zeros_like(thresholds),
        where=(precisions[:-1] + recalls[:-1]) != 0,
    )
    best_idx = int(np.argmax(f1_scores))
    optimal_thresh = float(thresholds[best_idx])
    best_f1 = float(f1_scores[best_idx])

    # Cap between 0.10 and 0.90 for practical industrial stability
    optimal_thresh = float(np.clip(optimal_thresh, 0.10, 0.85))
    return optimal_thresh, best_f1


def save_model_artifact(model: Any, metadata: Dict[str, Any]) -> None:
    """
    Saves trained scikit-learn model and associated metadata to models/ directory.
    """
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_FILE)
    logger.info(f"Saved best model to: {MODEL_FILE}")

    save_json(metadata, MODEL_METADATA_FILE)
    logger.info(f"Saved model metadata to: {MODEL_METADATA_FILE}")


def load_model_artifact() -> Tuple[Any, Dict[str, Any]]:
    """
    Loads saved model and metadata from disk.

    Returns:
        Tuple of (trained_pipeline_or_model, metadata_dict)
    """
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_FILE}. Please run train_model.py first."
        )
    model = joblib.load(MODEL_FILE)
    metadata = {}
    if MODEL_METADATA_FILE.exists():
        import json
        with open(MODEL_METADATA_FILE, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    return model, metadata
