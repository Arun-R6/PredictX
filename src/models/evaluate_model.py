"""
PredictX - Model Evaluation & Explainability Module
Generates ROC curves, Precision-Recall curves, confusion matrices,
feature importance rankings, and SHAP explainability analyses.
"""

import sys
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server/script rendering
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix
import shap

# Add project root to sys.path
current_file = Path(__file__).resolve()
project_root = current_file.parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from config.config import (
    FIGURES_DIR,
    TARGET_COLUMN,
    STANDARDIZED_FEATURES,
    ENGINEERED_FEATURES,
)
from src.data.preprocessing import load_train_test_data
from src.models.model_utils import load_model_artifact
from utils.helpers import logger


def get_feature_names_from_pipeline(pipeline) -> List[str]:
    """
    Extracts the transformed feature names out of the ColumnTransformer within the Pipeline.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    all_numeric = STANDARDIZED_FEATURES + ENGINEERED_FEATURES
    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    try:
        cat_features = list(cat_encoder.get_feature_names_out(["machine_type"]))
    except Exception:
        cat_features = ["machine_type_M", "machine_type_L"]
    return all_numeric + cat_features


def generate_evaluation_figures() -> Dict[str, Path]:
    """
    Evaluates the saved model pipeline on the test dataset.
    Generates and saves publication-quality visualization figures to reports/figures/.

    Returns:
        Dictionary of generated figure file paths.
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    pipeline, metadata = load_model_artifact()
    _, test_df = load_train_test_data()

    leakage_cols = ["udi", "product_id", TARGET_COLUMN, "twf", "hdf", "pwf", "osf", "rnf"]
    input_cols = [c for c in test_df.columns if c not in leakage_cols]

    X_test = test_df[input_cols]
    y_test = test_df[TARGET_COLUMN].values

    y_prob = pipeline.predict_proba(X_test)[:, 1]
    optimal_threshold = metadata.get("optimal_threshold", 0.50)
    y_pred = (y_prob >= optimal_threshold).astype(int)

    generated_paths: Dict[str, Path] = {}

    # 1. Confusion Matrix
    cm_path = FIGURES_DIR / "confusion_matrix.png"
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal (0)", "Failure (1)"],
        yticklabels=["Normal (0)", "Failure (1)"],
        cbar=False,
    )
    plt.title(f"PredictX Confusion Matrix (Thresh={optimal_threshold:.2f})", fontsize=12, fontweight="bold")
    plt.xlabel("Predicted Class", fontsize=10)
    plt.ylabel("True Class", fontsize=10)
    plt.tight_layout()
    plt.savefig(cm_path, dpi=200)
    plt.close()
    generated_paths["confusion_matrix"] = cm_path
    logger.info(f"Saved confusion matrix figure to: {cm_path}")

    # 2. ROC Curve
    roc_path = FIGURES_DIR / "roc_curve.png"
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = metadata.get("test_metrics", {}).get("roc_auc", 0.5)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="#0052cc", lw=2.5, label=f"ROC curve (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], color="#888888", linestyle="--", lw=1.5, label="Random Chance")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=10)
    plt.ylabel("True Positive Rate (Recall)", fontsize=10)
    plt.title("Receiver Operating Characteristic (ROC)", fontsize=12, fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(roc_path, dpi=200)
    plt.close()
    generated_paths["roc_curve"] = roc_path
    logger.info(f"Saved ROC curve figure to: {roc_path}")

    # 3. Precision-Recall Curve
    pr_path = FIGURES_DIR / "precision_recall_curve.png"
    precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = metadata.get("test_metrics", {}).get("pr_auc", 0.0)
    plt.figure(figsize=(6, 5))
    plt.plot(recall_vals, precision_vals, color="#ff5630", lw=2.5, label=f"PR curve (PR-AUC = {pr_auc:.3f})")
    plt.axvline(
        x=metadata.get("test_metrics", {}).get("recall", 0.5),
        color="#36b37e",
        linestyle="--",
        label=f"Opt Recall @ {optimal_threshold:.2f}",
    )
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("Recall", fontsize=10)
    plt.ylabel("Precision", fontsize=10)
    plt.title("Precision-Recall Curve (Focus: Class Imbalance)", fontsize=12, fontweight="bold")
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(pr_path, dpi=200)
    plt.close()
    generated_paths["pr_curve"] = pr_path
    logger.info(f"Saved PR curve figure to: {pr_path}")

    # 4. Feature Importance
    classifier = pipeline.named_steps["classifier"]
    feature_names = get_feature_names_from_pipeline(pipeline)
    if hasattr(classifier, "feature_importances_"):
        fi_path = FIGURES_DIR / "feature_importance.png"
        importances = classifier.feature_importances_
        fi_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
        fi_df = fi_df.sort_values(by="Importance", ascending=True)

        plt.figure(figsize=(8, 6))
        plt.barh(fi_df["Feature"], fi_df["Importance"], color="#0065ff")
        plt.xlabel("Relative Importance", fontsize=10)
        plt.title(f"Feature Importance ({metadata.get('model_name', 'Model')})", fontsize=12, fontweight="bold")
        plt.grid(True, axis="x", alpha=0.3)
        plt.tight_layout()
        plt.savefig(fi_path, dpi=200)
        plt.close()
        generated_paths["feature_importance"] = fi_path
        logger.info(f"Saved feature importance figure to: {fi_path}")

    # 5. SHAP Summary Plot
    try:
        shap_path = FIGURES_DIR / "shap_summary.png"
        fe_step = pipeline.named_steps["feature_engineer"]
        prep_step = pipeline.named_steps["preprocessor"]
        X_test_fe = fe_step.transform(X_test)
        X_test_trans = prep_step.transform(X_test_fe)

        # Sample 200 records for fast SHAP computation
        sample_indices = np.random.choice(len(X_test_trans), min(200, len(X_test_trans)), replace=False)
        X_sample = X_test_trans[sample_indices]

        explainer = shap.TreeExplainer(classifier)
        shap_values = explainer.shap_values(X_sample)

        # Handle binary classification shap_values formatting across shap versions
        if isinstance(shap_values, list) and len(shap_values) == 2:
            shap_vals_plot = shap_values[1]
        else:
            shap_vals_plot = shap_values

        plt.figure(figsize=(9, 6))
        shap.summary_plot(
            shap_vals_plot,
            X_sample,
            feature_names=feature_names,
            show=False,
            max_display=12,
        )
        plt.title("SHAP Global Feature Impact (SHAP Values)", fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.savefig(shap_path, dpi=200, bbox_inches="tight")
        plt.close()
        generated_paths["shap_summary"] = shap_path
        logger.info(f"Saved SHAP summary figure to: {shap_path}")
    except Exception as e:
        logger.warning(f"SHAP figure generation encountered a notice: {e}")

    return generated_paths


def compute_instance_shap_explanation(
    instance_df: pd.DataFrame,
) -> Tuple[List[str], np.ndarray, float]:
    """
    Computes local SHAP explanation for a single prediction instance.

    Args:
        instance_df: DataFrame with 1 row of raw machine parameters.

    Returns:
        Tuple of (feature_names, shap_contributions, base_value)
    """
    pipeline, _ = load_model_artifact()
    fe_step = pipeline.named_steps["feature_engineer"]
    prep_step = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    # Transform instance
    instance_fe = fe_step.transform(instance_df)
    instance_trans = prep_step.transform(instance_fe)
    feature_names = get_feature_names_from_pipeline(pipeline)

    explainer = shap.TreeExplainer(classifier)
    shap_vals = explainer.shap_values(instance_trans)

    if isinstance(shap_vals, list) and len(shap_vals) == 2:
        vals = shap_vals[1][0]
    elif len(shap_vals.shape) == 2:
        vals = shap_vals[0]
    else:
        vals = shap_vals

    base_val = float(explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value)
    return feature_names, vals, base_val


if __name__ == "__main__":
    figs = generate_evaluation_figures()
    print("Generated figures:")
    for name, path in figs.items():
        print(f" - {name}: {path}")
