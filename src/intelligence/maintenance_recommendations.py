"""
PredictX - Intelligent Maintenance Recommendation Engine
Generates context-aware, prescriptive maintenance procedures based on
detected mechanical anomalies, machine risk levels, and physics-based diagnostic rules.
"""

import sys
from pathlib import Path
from typing import Dict, Any, List

# Add project root to sys.path
current_file = Path(__file__).resolve()
project_root = current_file.parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from utils.helpers import logger


class MaintenanceRecommendationEngine:
    """
    Prescriptive Maintenance Recommendation Engine.
    Maps physical root causes and risk classifications to industrial maintenance workflows.
    """

    def generate_recommendations(
        self,
        risk_data: Dict[str, Any],
        fault_data: Dict[str, Any],
        machine_params: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """
        Synthesizes operational state into prioritized actionable maintenance tasks.

        Args:
            risk_data: Output from RiskAssessmentEngine.assess_risk().
            fault_data: Output from FaultDetector.analyze_telemetry().
            machine_params: Machine parameter dictionary.

        Returns:
            List of structured recommendation items.
        """
        recommendations: List[Dict[str, Any]] = []
        failure_risks = fault_data.get("failure_mode_risks", {})
        anomalies = fault_data.get("detected_anomalies", [])
        risk_category = risk_data.get("risk_category", "LOW RISK")
        m_type = str(machine_params.get("machine_type", "L")).upper()

        wear = float(machine_params.get("tool_wear", 0))
        torque = float(machine_params.get("torque", 40))
        rpm = float(machine_params.get("rotational_speed", 1500))
        proc_temp = float(machine_params.get("process_temperature", 310))
        air_temp = float(machine_params.get("air_temperature", 300))
        delta_temp = proc_temp - air_temp

        # 1. Multi-Condition Critical Escalation
        if len(anomalies) >= 2 and risk_category in ["CRITICAL RISK", "HIGH RISK"]:
            recommendations.append({
                "detected_problem": f"Compounded Multi-System Degradation ({len(anomalies)} concurrent anomalies)",
                "severity": "CRITICAL",
                "priority": "P1 - Immediate Intervention (Halt Spindle)",
                "action": "Initiate controlled emergency cycle stop. Tag-out machine for comprehensive multidisciplinary inspection.",
                "procedure": (
                    "1. Safely retract cutting spindle to home position.\n"
                    "2. Lock out / Tag out (LOTO) electrical disconnect.\n"
                    "3. Conduct simultaneous mechanical, thermal, and electrical telemetry diagnostics.\n"
                    "4. Re-calibrate sensor array before re-energizing."
                ),
                "parts_required": "Inspection kit, multi-point calibration gauges",
                "skillset": "Senior Electro-Mechanical Technician",
            })

        # 2. Tool Wear (TWF) Action
        if failure_risks.get("TWF", {}).get("active"):
            sev = failure_risks["TWF"]["severity"]
            priority = "P1 - Immediate (Within 1 Hour)" if sev == "CRITICAL" else "P2 - Within Current Shift"
            recommendations.append({
                "detected_problem": f"Cutting Tool Degradation (Accumulated Wear: {wear:.0f} min)",
                "severity": sev,
                "priority": priority,
                "action": "Inspect cutting insert edges and schedule immediate tooling replacement.",
                "procedure": (
                    "1. Inspect tool insert flank wear with optical comparator or micrometer.\n"
                    "2. Check for micro-chipping, cratering, and built-up edge (BUE).\n"
                    "3. Replace carbide insert / end mill with calibrated replacement.\n"
                    "4. Reset tool wear counter in CNC machine controller to 0 min."
                ),
                "parts_required": f"Replacement tooling insert (Type {m_type} specification)",
                "skillset": "CNC Tooling Specialist / Machinist",
            })

        # 3. Heat Dissipation (HDF) Action
        if failure_risks.get("HDF", {}).get("active"):
            sev = failure_risks["HDF"]["severity"]
            priority = "P1 - Immediate (Within 2 Hours)" if sev == "CRITICAL" else "P3 - Next Planned Downtime"
            recommendations.append({
                "detected_problem": f"Thermal Heat Dissipation Failure (Delta-T={delta_temp:.2f} K at {rpm:.0f} rpm)",
                "severity": sev,
                "priority": priority,
                "action": "Inspect liquid cooling circulation, heat exchangers, and convective air intake ducting.",
                "procedure": (
                    "1. Verify coolant pressure, reservoir level, and flow rate sensors.\n"
                    "2. Inspect and de-clog air intake filters around the spindle housing.\n"
                    "3. Check heat exchanger fans for operational rotation.\n"
                    "4. Calibrate process and ambient thermocouple temperature probes."
                ),
                "parts_required": "Coolant fluid refill, air filtration cartridges, thermocouple sensors",
                "skillset": "HVAC & Thermal Plant Engineer",
            })

        # 4. Power Failure (PWF) Action
        if failure_risks.get("PWF", {}).get("active"):
            mech_power = fault_data.get("operational_metrics", {}).get("mechanical_power_W", 0)
            priority = "P1 - Immediate (Within 1 Hour)"
            action_desc = "Stall risk / drive motor starvation" if mech_power < 3500 else "Motor electrical overload trip"
            recommendations.append({
                "detected_problem": f"Spindle Drive Power Anomalous Operation ({mech_power:.0f} W - {action_desc})",
                "severity": "CRITICAL",
                "priority": priority,
                "action": "Inspect electrical motor drive, Variable Frequency Drive (VFD), and inverter circuitry.",
                "procedure": (
                    "1. Measure phase-to-phase current draw and voltage balance on motor leads.\n"
                    "2. Inspect VFD error fault code history for overcurrent / undervoltage events.\n"
                    "3. Check spindle motor rotor winding insulation resistance (Megger test).\n"
                    "4. Verify spindle mechanical freedom to eliminate mechanical binding."
                ),
                "parts_required": "VFD inverter fuses, motor power leads, cable harness",
                "skillset": "Industrial Electrical Engineer",
            })

        # 5. Overstrain Failure (OSF) Action
        if failure_risks.get("OSF", {}).get("active"):
            sev = failure_risks["OSF"]["severity"]
            priority = "P1 - Immediate" if sev == "CRITICAL" else "P2 - Within Current Shift"
            recommendations.append({
                "detected_problem": f"Mechanical Overstrain (Strain Product: {wear * torque:.0f} min*Nm)",
                "severity": sev,
                "priority": priority,
                "action": "Reduce feed rate / cutting depth and check drive shaft & gearbox mechanical backlash.",
                "procedure": (
                    "1. Immediately decrease feed rate by 15-25% to relieve cutting torque.\n"
                    "2. Inspect spindle bearings, drive belts, and gearbox for mechanical backlash or excessive play.\n"
                    "3. Lubricate linear guide ways and ball screws.\n"
                    "4. Verify tool offset parameters and workpiece clamping rigidity."
                ),
                "parts_required": "High-pressure spindle grease, replacement drive belt",
                "skillset": "Senior Mechanical Millwright",
            })

        # 6. High Torque Isolated Deviation
        if torque > 60 and not any(r["detected_problem"].startswith("Mechanical Overstrain") for r in recommendations):
            recommendations.append({
                "detected_problem": f"High Cutting Torque ({torque:.1f} Nm)",
                "severity": "MEDIUM",
                "priority": "P3 - Next Planned Downtime",
                "action": "Check mechanical transmission loading and inspect material hardness uniformity.",
                "procedure": (
                    "1. Inspect workpiece raw material batch for high-hardness alloy variations.\n"
                    "2. Review CNC feed rate override setting.\n"
                    "3. Inspect gearbox lubrication fluid clarity and viscosity."
                ),
                "parts_required": "Gearbox lubricant sample kit",
                "skillset": "Mechanical Maintenance Technician",
            })

        # 7. Nominal / Healthy State Default
        if not recommendations:
            recommendations.append({
                "detected_problem": "None - System Operating Within Standard Envelope",
                "severity": "LOW",
                "priority": "P4 - Routine Scheduled Inspection",
                "action": "Continue normal production cycle. Maintain standard shift inspection logs.",
                "procedure": (
                    "1. Log standard operational parameters in digital plant maintenance record.\n"
                    "2. Verify coolant fluid levels during standard shift handover.\n"
                    "3. Keep cutting chamber clean of excessive metal swarf."
                ),
                "parts_required": "None",
                "skillset": "Machine Operator",
            })

        return recommendations
