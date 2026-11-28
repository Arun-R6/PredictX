"""
PredictX - Intelligent Fault Detection Module
Analyzes physical operating telemetry, checks engineering anomaly thresholds,
and detects root cause failure modes (TWF, HDF, PWF, OSF, RNF) based on
the AI4I dataset's documented physical failure mechanics and statistical deviations.
"""

import sys
import math
from pathlib import Path
from typing import Dict, Any, List

# Add project root to sys.path
current_file = Path(__file__).resolve()
project_root = current_file.parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from config.config import OPERATIONAL_LIMITS
from utils.helpers import logger


class FaultDetector:
    """
    Physical and statistical fault detection engine.
    Identifies specific operational anomalies and potential failure modes:
    - Tool Wear Failure (TWF)
    - Heat Dissipation Failure (HDF)
    - Power Failure (PWF)
    - Overstrain Failure (OSF)
    - Random/Unclassified Anomalies (RNF)
    """

    def __init__(self, limits: Dict[str, float] = None):
        self.limits = limits or OPERATIONAL_LIMITS

    def analyze_telemetry(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyzes a set of machine operating parameters and detects active anomalies.

        Args:
            params: Dictionary containing:
                - machine_type ('L', 'M', or 'H')
                - air_temperature (K)
                - process_temperature (K)
                - rotational_speed (rpm)
                - torque (Nm)
                - tool_wear (min)

        Returns:
            Dictionary containing:
                - detected_anomalies: list of anomaly descriptions
                - failure_mode_risks: dict mapping failure mode to risk flags and scores
                - primary_fault: dominant diagnosed failure mode
                - engineering_explanation: contextual rationale
                - operational_metrics: computed physical metrics
        """
        m_type = str(params.get("machine_type", "L")).strip().upper()
        air_temp = float(params.get("air_temperature", 300.0))
        proc_temp = float(params.get("process_temperature", 310.0))
        rpm = float(params.get("rotational_speed", 1500.0))
        torque = float(params.get("torque", 40.0))
        wear = float(params.get("tool_wear", 0.0))

        # 1. Physics Calculations
        delta_temp = proc_temp - air_temp
        omega = (2 * math.pi * rpm) / 60.0  # rad/s
        mech_power = torque * omega         # Watts
        strain_product = wear * torque      # min * Nm

        operational_metrics = {
            "temp_difference_K": round(delta_temp, 2),
            "mechanical_power_W": round(mech_power, 1),
            "strain_product_min_Nm": round(strain_product, 1),
            "torque_speed_ratio": round(torque / max(rpm, 1), 4),
        }

        detected_anomalies: List[Dict[str, str]] = []
        failure_mode_risks: Dict[str, Dict[str, Any]] = {
            "TWF": {"active": False, "severity": "NORMAL", "description": "Tool wear within safe threshold."},
            "HDF": {"active": False, "severity": "NORMAL", "description": "Heat dissipation within nominal limits."},
            "PWF": {"active": False, "severity": "NORMAL", "description": "Mechanical power within operating envelope."},
            "OSF": {"active": False, "severity": "NORMAL", "description": "Strain product below mechanical limits."},
            "RNF": {"active": False, "severity": "NORMAL", "description": "No unclassified anomalous variance."},
        }

        # --- Rule 1: Tool Wear Failure (TWF) ---
        # AI4I doc: Tools fail between 200 and 240 minutes of cumulative wear
        if wear >= self.limits["tool_wear_critical"]:
            failure_mode_risks["TWF"] = {
                "active": True,
                "severity": "CRITICAL",
                "description": f"Tool wear ({wear:.0f} min) exceeds critical failure boundary (≥210 min).",
            }
            detected_anomalies.append({
                "component": "Cutting Tool",
                "condition": "Severe Tool Wear",
                "detail": f"Wear time is {wear:.0f} min (critical zone 200–240 min). Flank wear may compromise dimensional precision and cause tool fracture.",
                "severity": "CRITICAL",
            })
        elif wear >= self.limits["tool_wear_warning"]:
            failure_mode_risks["TWF"] = {
                "active": True,
                "severity": "WARNING",
                "description": f"Tool wear ({wear:.0f} min) is approaching the maintenance threshold (≥180 min).",
            }
            detected_anomalies.append({
                "component": "Cutting Tool",
                "condition": "Elevated Tool Wear",
                "detail": f"Wear time is {wear:.0f} min. Tool is entering degraded life stage.",
                "severity": "WARNING",
            })

        # --- Rule 2: Heat Dissipation Failure (HDF) ---
        # AI4I doc: HDF caused if delta_temp < 8.6 K AND rotational speed < 1380 rpm
        if delta_temp < self.limits["min_temp_diff"] and rpm < self.limits["rotational_speed_min"]:
            failure_mode_risks["HDF"] = {
                "active": True,
                "severity": "CRITICAL",
                "description": f"Heat dissipation failure: Delta-T ({delta_temp:.2f} K < 8.6 K) with low airflow speed ({rpm:.0f} rpm < 1380 rpm).",
            }
            detected_anomalies.append({
                "component": "Cooling & Thermal System",
                "condition": "Heat Dissipation Breakdown",
                "detail": f"Process-to-air temperature gradient Delta-T={delta_temp:.2f} K is below 8.6 K while airflow/spindle speed is low ({rpm:.0f} rpm). Inadequate convective heat removal.",
                "severity": "CRITICAL",
            })
        elif delta_temp < self.limits["min_temp_diff"]:
            failure_mode_risks["HDF"] = {
                "active": True,
                "severity": "WARNING",
                "description": f"Low thermal gradient Delta-T ({delta_temp:.2f} K < 8.6 K). Monitor cooling airflow.",
            }
            detected_anomalies.append({
                "component": "Thermal Gradient",
                "condition": "Low Temperature Difference",
                "detail": f"Delta-T is {delta_temp:.2f} K. Reduced thermal headroom between process and environment.",
                "severity": "WARNING",
            })

        # --- Rule 3: Power Failure (PWF) ---
        # AI4I doc: PWF occurs if power < 3500 W (stall/underpower) or > 9000 W (overload)
        if mech_power < self.limits["power_min"]:
            failure_mode_risks["PWF"] = {
                "active": True,
                "severity": "CRITICAL",
                "description": f"Under-power stall condition: {mech_power:.0f} W (< 3500 W limit).",
            }
            detected_anomalies.append({
                "component": "Spindle Drive Motor",
                "condition": "Mechanical Motor Underpower / Stall Risk",
                "detail": f"Power draw is {mech_power:.0f} W. Inadequate cutting energy or spindle stalling.",
                "severity": "CRITICAL",
            })
        elif mech_power > self.limits["power_max"]:
            failure_mode_risks["PWF"] = {
                "active": True,
                "severity": "CRITICAL",
                "description": f"Over-power trip condition: {mech_power:.0f} W (> 9000 W limit).",
            }
            detected_anomalies.append({
                "component": "Spindle Drive Motor",
                "condition": "Motor Overload / Trip Risk",
                "detail": f"Calculated mechanical power is {mech_power:.0f} W, exceeding electrical trip threshold (9000 W).",
                "severity": "CRITICAL",
            })

        # --- Rule 4: Overstrain Failure (OSF) ---
        # AI4I doc: Product of tool wear and torque exceeds:
        # L: 13,000 min*Nm, M: 12,000 min*Nm, H: 11,000 min*Nm
        limit_osf = (
            self.limits["overstrain_h_limit"] if m_type == "H"
            else self.limits["overstrain_m_limit"] if m_type == "M"
            else self.limits["overstrain_l_limit"]
        )

        if strain_product >= limit_osf:
            failure_mode_risks["OSF"] = {
                "active": True,
                "severity": "CRITICAL",
                "description": f"Overstrain limit exceeded: Strain product ({strain_product:.0f} min*Nm ≥ {limit_osf} min*Nm for Type {m_type}).",
            }
            detected_anomalies.append({
                "component": "Drive Train & Tool Interface",
                "condition": "Mechanical Overstrain",
                "detail": f"Product of tool wear and cutting torque is {strain_product:.0f} min*Nm (limit for Type {m_type} is {limit_osf} min*Nm). High mechanical fatigue fracture risk.",
                "severity": "CRITICAL",
            })
        elif strain_product >= 0.85 * limit_osf:
            failure_mode_risks["OSF"] = {
                "active": True,
                "severity": "WARNING",
                "description": f"Approaching overstrain limit ({strain_product:.0f} min*Nm / {limit_osf} min*Nm).",
            }
            detected_anomalies.append({
                "component": "Drive Train & Tool Interface",
                "condition": "Elevated Mechanical Strain",
                "detail": f"Strain product is at {strain_product / limit_osf:.1%} of rated threshold.",
                "severity": "WARNING",
            })

        # --- Additional Parameter Checks ---
        if torque > self.limits["torque_max"]:
            detected_anomalies.append({
                "component": "Spindle Gearbox",
                "condition": "High Cutting Torque",
                "detail": f"Torque is {torque:.1f} Nm (typical nominal ~40 Nm). Indicates heavy cutting load or material jamming.",
                "severity": "WARNING",
            })

        if air_temp > self.limits["air_temp_max"]:
            detected_anomalies.append({
                "component": "Ambient Environment",
                "condition": "High Ambient Temperature",
                "detail": f"Ambient air temperature is {air_temp:.1f} K (~{air_temp-273.15:.1f} °C). Reduces passive cooling efficiency.",
                "severity": "WARNING",
            })

        # Determine Primary Fault
        active_critical = [k for k, v in failure_mode_risks.items() if v["severity"] == "CRITICAL"]
        active_warning = [k for k, v in failure_mode_risks.items() if v["severity"] == "WARNING"]

        if active_critical:
            primary_fault = active_critical[0]
        elif active_warning:
            primary_fault = active_warning[0]
        elif len(detected_anomalies) > 0:
            primary_fault = "PARAMETER_DEVIATION"
        else:
            primary_fault = "NONE"

        # Engineering explanation
        if primary_fault != "NONE":
            explanation = (
                f"Active diagnostic detection: Primary suspect condition is [{primary_fault}]. "
                f"Identified {len(detected_anomalies)} parameter deviation(s). "
                "Note: These thresholds are calibrated to the empirical physics and data distributions "
                "of the AI4I industrial benchmark and represent operational risk indicators rather than "
                "universal legal or statutory manufacturing safety limits."
            )
        else:
            explanation = "All monitored operating parameters are currently within nominal operational envelopes."

        return {
            "detected_anomalies": detected_anomalies,
            "failure_mode_risks": failure_mode_risks,
            "primary_fault": primary_fault,
            "engineering_explanation": explanation,
            "operational_metrics": operational_metrics,
        }
