"""
PredictX - Machine Risk Assessment Module
Combines machine learning failure probabilities with engineering stress metrics
to compute an asset Health Index (0-100%) and classify operating risk:
LOW RISK, MEDIUM RISK, HIGH RISK, CRITICAL RISK.
Clearly delineates model predicted probability vs historical empirical failure rates.
"""

import sys
from pathlib import Path
from typing import Dict, Any

# Add project root to sys.path
current_file = Path(__file__).resolve()
project_root = current_file.parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from config.config import RISK_THRESHOLDS
from utils.helpers import logger


class RiskAssessmentEngine:
    """
    Evaluates machine asset health and classifies multi-tiered risk.
    """

    def __init__(self, thresholds: Dict[str, float] = None):
        self.thresholds = thresholds or RISK_THRESHOLDS

    def assess_risk(
        self,
        failure_prob: float,
        fault_analysis: Dict[str, Any],
        machine_params: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Assesses machine operational risk.

        Args:
            failure_prob: ML model predicted failure probability (0.0 to 1.0).
            fault_analysis: Output from FaultDetector.analyze_telemetry().
            machine_params: Raw machine input dictionary.

        Returns:
            Dictionary containing:
                - risk_category: 'LOW RISK' | 'MEDIUM RISK' | 'HIGH RISK' | 'CRITICAL RISK'
                - health_index: float (0.0% to 100.0%)
                - risk_score: float (0.0 to 100.0)
                - risk_factors: list of dominant contributing stress factors
                - explanation: comprehensive risk explanation
                - statistical_context: explicit distinction of prob vs fleet failure rate
        """
        prob = float(np_clip := max(0.0, min(1.0, failure_prob)))

        # 1. Physical Penalty Calculation
        anomalies = fault_analysis.get("detected_anomalies", [])
        num_critical_anomalies = sum(1 for a in anomalies if a.get("severity") == "CRITICAL")
        num_warning_anomalies = sum(1 for a in anomalies if a.get("severity") == "WARNING")

        # 2. Compute Health Index (0 to 100%)
        # Base health is inversely proportional to ML failure probability
        base_health = (1.0 - prob) * 100.0

        # Physical penalty: 20 pts per critical anomaly, 8 pts per warning anomaly
        physical_penalty = (num_critical_anomalies * 20.0) + (num_warning_anomalies * 8.0)
        health_index = max(0.0, min(100.0, base_health - (physical_penalty * 0.4)))
        risk_score = 100.0 - health_index

        # 3. Determine Risk Category based on configurable thresholds
        low_limit = self.thresholds.get("low", 0.20)
        med_limit = self.thresholds.get("medium", 0.50)
        high_limit = self.thresholds.get("high", 0.75)

        if prob >= high_limit or num_critical_anomalies >= 1 or health_index < 35.0:
            category = "CRITICAL RISK"
            color = "#d32f2f"  # Red
            badge = "CRITICAL"
        elif prob >= med_limit or num_warning_anomalies >= 2 or health_index < 60.0:
            category = "HIGH RISK"
            color = "#f57c00"  # Orange
            badge = "HIGH"
        elif prob >= low_limit or num_warning_anomalies >= 1 or health_index < 80.0:
            category = "MEDIUM RISK"
            color = "#fbc02d"  # Amber
            badge = "MEDIUM"
        else:
            category = "LOW RISK"
            color = "#388e3c"  # Green
            badge = "LOW"

        # 4. Synthesize Risk Factors
        risk_factors = []
        if prob >= 0.50:
            risk_factors.append(f"High statistical model failure probability ({prob:.1%})")
        for a in anomalies:
            risk_factors.append(f"{a['condition']} on {a['component']}")

        if not risk_factors:
            risk_factors.append("Nominal operational telemetry without notable stress factors.")

        # 5. Methodological / Statistical Context Documentation
        statistical_context = (
            "STATISTICAL INTERPRETATION NOTE: "
            f"The predicted failure probability of {prob:.1%} represents the model's conditional confidence "
            "based on the current multidimensional sensor state. This differs from the overall empirical fleet "
            "failure rate (approx. 3.39% in the AI4I baseline). A high probability indicates that machines exhibiting "
            "these operating symptoms historically experienced rapid breakdown, not a guarantee of failure timing."
        )

        return {
            "risk_category": category,
            "badge": badge,
            "color": color,
            "health_index": round(health_index, 1),
            "risk_score": round(risk_score, 1),
            "failure_probability": round(prob, 4),
            "risk_factors": risk_factors,
            "statistical_context": statistical_context,
            "thresholds_used": self.thresholds,
        }
