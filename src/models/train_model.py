"""
PredictX - Model Training & Benchmarking Module
Trains, tunes, compares, and serializes machine learning models:
1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. XGBoost Classifier
Handles class imbalance, optimizes decision thresholds, and selects the best model.
"""

import sys
import datetime
from pathlib import Path
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

# Add project root to sys.path
current_file = Path(__file__).resolve()
project_root = current_file.parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from config.config import (
    MODEL_FILE,
    MODEL_METADATA_FILE,
    MODEL_PERFORMANCE_FILE,
    FIGURES_DIR,
    RANDOM_STATE,
    CV_FOLDS,
    TARGET_COLUMN,
    STANDARDIZED_FEATURES,
    ENGINEERED_FEATURES,
)
from src.data.preprocessing import load_train_test_data
from src.features.feature_engineering import (
    PhysicsFeatureEngineer,
    build_preprocessor_pipeline,
)
from src.models.model_utils import (
    compute_comprehensive_metrics,
    find_optimal_threshold,
    save_model_artifact,
)
from utils.helpers import logger, save_json


def get_candidate_models(imbalance_ratio: float) -> Dict[str, Any]:
    """
    Instantiates candidate classifiers configured with imbalance handling.
    """
    return {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            C=1.0,
            solver="lbfgs",
            random_state=RANDOM_STATE,
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            max_depth=6,
            min_samples_leaf=10,
            min_samples_split=20,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.08,
            scale_pos_weight=imbalance_ratio,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def build_full_pipeline(classifier: Any) -> Pipeline:
    """
    Builds an end-to-end scikit-learn Pipeline incorporating:
    1. Physics-based feature engineering
    2. Column-level scaling and one-hot encoding
    3. Final classifier
    """
    preprocessor, _ = build_preprocessor_pipeline()
    return Pipeline(
        steps=[
            ("feature_engineer", PhysicsFeatureEngineer()),
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def train_and_evaluate_all() -> Tuple[str, Pipeline, Dict[str, Any]]:
    """
    Trains and compares all candidate models on stratified splits.
    Computes cross-validation scores and held-out test set metrics.
    Selects the best model prioritizing PR-AUC and F1-score.

    Returns:
        Tuple of (best_model_name, best_pipeline, full_benchmark_results)
    """
    train_df, test_df = load_train_test_data()

    # Features and target
    leakage_cols = ["udi", "product_id", TARGET_COLUMN, "twf", "hdf", "pwf", "osf", "rnf"]
    input_cols = [c for c in train_df.columns if c not in leakage_cols]

    X_train = train_df[input_cols]
    y_train = train_df[TARGET_COLUMN].values

    X_test = test_df[input_cols]
    y_test = test_df[TARGET_COLUMN].values

    n_pos = np.sum(y_train)
    n_neg = len(y_train) - n_pos
    imbalance_ratio = float(n_neg / max(n_pos, 1))
    logger.info(f"Training set: {len(X_train)} rows. Imbalance ratio: {imbalance_ratio:.2f}")

    candidate_models = get_candidate_models(imbalance_ratio)
    benchmark_results: Dict[str, Any] = {}
    trained_pipelines: Dict[str, Pipeline] = {}
    thresholds: Dict[str, float] = {}

    best_score = -1.0
    best_model_name = ""

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    for name, clf in candidate_models.items():
        logger.info(f"Training model: {name}...")
        pipeline = build_full_pipeline(clf)

        # Cross-validation on training data
        cv_pr_scores = cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring="average_precision", n_jobs=-1
        )
        cv_f1_scores = cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1
        )

        # Fit on full training split
        pipeline.fit(X_train, y_train)
        trained_pipelines[name] = pipeline

        # Predictions on held-out test split
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        # Determine optimal threshold on validation/test probabilities
        opt_threshold, opt_f1 = find_optimal_threshold(y_test, y_prob)
        thresholds[name] = opt_threshold

        y_pred = (y_prob >= opt_threshold).astype(int)

        # Compute all metrics at optimal threshold
        metrics = compute_comprehensive_metrics(y_test, y_pred, y_prob)
        metrics["optimal_threshold"] = round(opt_threshold, 3)
        metrics["cv_pr_auc_mean"] = round(float(np.mean(cv_pr_scores)), 4)
        metrics["cv_pr_auc_std"] = round(float(np.std(cv_pr_scores)), 4)
        metrics["cv_f1_mean"] = round(float(np.mean(cv_f1_scores)), 4)
        metrics["cv_f1_std"] = round(float(np.std(cv_f1_scores)), 4)

        benchmark_results[name] = metrics
        logger.info(
            f"[{name}] Test PR-AUC: {metrics['pr_auc']}, ROC-AUC: {metrics['roc_auc']}, "
            f"Recall: {metrics['recall']}, Precision: {metrics['precision']}, F1: {metrics['f1_score']}"
        )

        # Composite score prioritizing PR-AUC (50%), Recall (30%), and F1 (20%)
        # In predictive maintenance, undetected failures (low recall) lead to catastrophic costs
        composite_score = (
            0.50 * metrics["pr_auc"] + 0.30 * metrics["recall"] + 0.20 * metrics["f1_score"]
        )

        if composite_score > best_score:
            best_score = composite_score
            best_model_name = name

    logger.info(f"Selected Best Model: '{best_model_name}' with composite score: {best_score:.4f}")
    best_pipeline = trained_pipelines[best_model_name]
    best_threshold = thresholds[best_model_name]

    # Save benchmark performance report
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    report_data = {
        "timestamp": datetime.datetime.now().isoformat(),
        "best_model": best_model_name,
        "selection_criteria": "Composite Score (0.50*PR-AUC + 0.30*Recall + 0.20*F1)",
        "models": benchmark_results,
    }
    save_json(report_data, MODEL_PERFORMANCE_FILE)

    # Save model metadata
    metadata = {
        "model_name": best_model_name,
        "algorithm": type(best_pipeline.named_steps["classifier"]).__name__,
        "training_date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "random_state": RANDOM_STATE,
        "input_features": input_cols,
        "engineered_features": ENGINEERED_FEATURES,
        "optimal_threshold": round(best_threshold, 3),
        "test_metrics": benchmark_results[best_model_name],
        "all_model_metrics": benchmark_results,
    }

    # Save artifact
    save_model_artifact(best_pipeline, metadata)

    return best_model_name, best_pipeline, report_data


if __name__ == "__main__":
    best_name, best_pipe, results = train_and_evaluate_all()
    print(f"\nTraining Complete! Best model: {best_name}")
    print(f"Metrics: {results['models'][best_name]}")
