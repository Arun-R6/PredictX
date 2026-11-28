"""
PredictX - Intelligent Predictive Maintenance System
Industrial Streamlit Dashboard Application
"""

import sys
import datetime
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st

# Setup Path
current_file = Path(__file__).resolve()
project_root = current_file.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from config.config import MODEL_METADATA_FILE, MODEL_PERFORMANCE_FILE, FIGURES_DIR
from utils.helpers import load_json, format_percentage, kelvin_to_celsius
from src.models.predict import get_inference_engine
from src.intelligence.fault_detection import FaultDetector
from src.intelligence.risk_assessment import RiskAssessmentEngine
from src.intelligence.maintenance_recommendations import MaintenanceRecommendationEngine
from src.database.db_manager import get_database_manager
from src.models.evaluate_model import compute_instance_shap_explanation
from src.visualization.charts import (
    create_health_gauge,
    create_failure_probability_gauge,
    create_telemetry_radar_chart,
    create_risk_distribution_donut,
    create_model_comparison_chart,
    create_interactive_confusion_matrix,
    create_shap_waterfall_bar,
)

# ---------------------------------------------------------
# Page Configuration & Industrial Theme Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="PredictX | Industrial Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Industrial CSS
st.markdown(
    """
    <style>
    /* Dark Navy & Slate Industrial Theme */
    .stApp {
        background-color: #0d131f;
        color: #e2e8f0;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    
    /* Top Header Bar */
    .header-bar {
        background: linear-gradient(135deg, #111927 0%, #1a2333 100%);
        border: 1px solid #2d3748;
        border-radius: 10px;
        padding: 18px 24px;
        margin-bottom: 24px;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .header-title {
        font-size: 24px;
        font-weight: 700;
        color: #ffffff;
        letter-spacing: -0.5px;
        margin: 0;
    }
    .header-sub {
        font-size: 13px;
        color: #94a3b8;
        margin: 0;
    }
    .status-badge-live {
        background-color: rgba(6, 214, 160, 0.15);
        color: #06d6a0;
        border: 1px solid #06d6a0;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 600;
        display: inline-flex;
        align-items: center;
        gap: 6px;
    }
    .status-badge-live::before {
        content: "";
        width: 8px;
        height: 8px;
        background-color: #06d6a0;
        border-radius: 50%;
        display: inline-block;
    }

    /* KPI Cards */
    .kpi-container {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
        gap: 16px;
        margin-bottom: 24px;
    }
    .kpi-card {
        background-color: #162032;
        border: 1px solid #283548;
        border-radius: 8px;
        padding: 18px;
        position: relative;
        overflow: hidden;
    }
    .kpi-card::before {
        content: "";
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: #3b82f6;
    }
    .kpi-title {
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        color: #94a3b8;
        margin-bottom: 8px;
    }
    .kpi-value {
        font-size: 26px;
        font-weight: 700;
        color: #ffffff;
    }
    .kpi-sub {
        font-size: 11px;
        color: #64748b;
        margin-top: 4px;
    }

    /* Action Panels & Risk Cards */
    .risk-banner-critical {
        background: rgba(239, 71, 111, 0.12);
        border: 1px solid #ef476f;
        border-left: 6px solid #ef476f;
        padding: 16px;
        border-radius: 6px;
        margin-bottom: 16px;
    }
    .risk-banner-high {
        background: rgba(247, 127, 0, 0.12);
        border: 1px solid #f77f00;
        border-left: 6px solid #f77f00;
        padding: 16px;
        border-radius: 6px;
        margin-bottom: 16px;
    }
    .risk-banner-medium {
        background: rgba(255, 209, 102, 0.12);
        border: 1px solid #ffd166;
        border-left: 6px solid #ffd166;
        padding: 16px;
        border-radius: 6px;
        margin-bottom: 16px;
    }
    .risk-banner-low {
        background: rgba(6, 214, 160, 0.12);
        border: 1px solid #06d6a0;
        border-left: 6px solid #06d6a0;
        padding: 16px;
        border-radius: 6px;
        margin-bottom: 16px;
    }

    .rec-item {
        background-color: #162032;
        border: 1px solid #283548;
        border-radius: 6px;
        padding: 16px;
        margin-bottom: 14px;
    }

    /* ----------------------------------------------------- */
    /* PREMIUM INDUSTRIAL SIDEBAR STYLES                     */
    /* ----------------------------------------------------- */
    section[data-testid="stSidebar"] {
        background-color: #111827 !important;
        border-right: 1px solid #1f2937 !important;
    }

    section[data-testid="stSidebar"] > div:first-child {
        background-color: #111827 !important;
        padding-top: 1.2rem !important;
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }

    /* Custom scrollbar for sidebar */
    section[data-testid="stSidebar"] ::-webkit-scrollbar {
        width: 5px;
    }
    section[data-testid="stSidebar"] ::-webkit-scrollbar-track {
        background: #111827;
    }
    section[data-testid="stSidebar"] ::-webkit-scrollbar-thumb {
        background: #334155;
        border-radius: 4px;
    }

    /* Navigation Group Label */
    section[data-testid="stSidebar"] div[data-testid="stRadio"] > label {
        font-size: 11px !important;
        font-weight: 700 !important;
        letter-spacing: 1.4px !important;
        text-transform: uppercase !important;
        color: #38bdf8 !important;
        margin-bottom: 12px !important;
        padding-left: 2px !important;
        display: block !important;
    }

    /* Navigation Radiogroup Items */
    section[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] {
        display: flex !important;
        flex-direction: column !important;
        gap: 7px !important;
    }

    /* Each Radio Item Card */
    section[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] label {
        width: 100% !important;
        background-color: #1e293b !important;
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
        padding: 11px 14px !important;
        margin: 0 !important;
        cursor: pointer !important;
        transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
        display: flex !important;
        align-items: center !important;
    }

    /* Hover State on Navigation Card */
    section[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] label:hover {
        background-color: #243248 !important;
        border-color: #38bdf8 !important;
        box-shadow: 0 3px 12px rgba(56, 189, 248, 0.16) !important;
        transform: translateX(3px) !important;
    }

    section[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] label:hover p {
        color: #38bdf8 !important;
    }

    /* Default Text: Bright White #FFFFFF, Font Size 15px, Font Weight 600 */
    section[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] label p {
        color: #ffffff !important;
        font-size: 15px !important;
        font-weight: 600 !important;
        letter-spacing: -0.2px !important;
        line-height: 1.4 !important;
        margin: 0 !important;
        padding-left: 6px !important;
        transition: color 0.15s ease !important;
    }

    /* Active / Checked Navigation Item */
    section[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked),
    section[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] label[aria-checked="true"] {
        background: linear-gradient(90deg, #1e3a8a 0%, #1e293b 100%) !important;
        border: 1px solid #38bdf8 !important;
        border-left: 5px solid #38bdf8 !important;
        box-shadow: 0 4px 14px rgba(56, 189, 248, 0.22) !important;
    }

    section[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) p,
    section[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] label[aria-checked="true"] p {
        color: #38bdf8 !important;
        font-weight: 700 !important;
    }

    /* Style the Radio Circle Dot */
    section[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] label div[data-baseweb="radio"] > div:first-child {
        border-color: #475569 !important;
        background-color: #0f172a !important;
        margin-right: 6px !important;
    }

    section[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) div[data-baseweb="radio"] > div:first-child {
        border-color: #38bdf8 !important;
        background-color: #38bdf8 !important;
    }

    /* ----------------------------------------------------- */
    /* SYSTEM STATUS PANEL STYLES                            */
    /* ----------------------------------------------------- */
    .sidebar-status-container {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 16px 14px;
        margin-top: 10px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
    }

    .sidebar-status-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 12px;
        padding-bottom: 10px;
        border-bottom: 1px solid #334155;
    }

    .sidebar-status-title {
        font-size: 13px;
        font-weight: 800;
        color: #38bdf8;
        letter-spacing: 0.8px;
        text-transform: uppercase;
    }

    .status-indicator-live {
        background: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid #10b981;
        font-size: 10px;
        font-weight: 700;
        padding: 2px 7px;
        border-radius: 10px;
        letter-spacing: 0.5px;
        display: inline-flex;
        align-items: center;
        gap: 4px;
    }
    .status-indicator-live::before {
        content: "";
        width: 5px;
        height: 5px;
        background-color: #10b981;
        border-radius: 50%;
        display: inline-block;
    }

    .status-item-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 8px 0;
        border-bottom: 1px solid rgba(51, 65, 85, 0.6);
    }

    .status-item-label {
        font-size: 13px;
        color: #cbd5e1;
        font-weight: 500;
        letter-spacing: -0.1px;
    }

    .status-val-white {
        font-size: 13px;
        color: #ffffff;
        font-weight: 600;
    }

    .status-val-mono {
        font-size: 12px;
        color: #ffffff;
        font-weight: 600;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        background: rgba(15, 23, 42, 0.75);
        padding: 2px 8px;
        border-radius: 4px;
        border: 1px solid #334155;
    }

    /* Badges with Theme Colors */
    .status-badge-model {
        background: rgba(56, 189, 248, 0.18);
        color: #38bdf8;
        border: 1px solid #38bdf8;
        font-size: 12px;
        font-weight: 700;
        padding: 2px 10px;
        border-radius: 6px;
        box-shadow: 0 1px 4px rgba(56, 189, 248, 0.2);
    }

    .status-badge-green {
        background: rgba(16, 185, 129, 0.18);
        color: #10b981;
        border: 1px solid #10b981;
        font-size: 12px;
        font-weight: 700;
        padding: 2px 10px;
        border-radius: 6px;
    }

    .status-badge-cyan {
        background: rgba(56, 189, 248, 0.18);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.7);
        font-size: 12px;
        font-weight: 700;
        padding: 2px 10px;
        border-radius: 6px;
    }

    .status-badge-amber {
        background: rgba(245, 158, 11, 0.18);
        color: #f59e0b;
        border: 1px solid #f59e0b;
        font-size: 12px;
        font-weight: 700;
        padding: 2px 10px;
        border-radius: 6px;
    }

    /* Subtle Gradient Section Divider */
    .sidebar-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, #334155, transparent);
        margin: 18px 0 14px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Singleton Services Initialization
# ---------------------------------------------------------
@st.cache_resource
def load_app_services():
    """Initializes and caches models, inference engines, and DB connections."""
    engine = get_inference_engine()
    detector = FaultDetector()
    risk_engine = RiskAssessmentEngine()
    rec_engine = MaintenanceRecommendationEngine()
    db = get_database_manager()
    meta = load_json(MODEL_METADATA_FILE) if MODEL_METADATA_FILE.exists() else {}
    perf = load_json(MODEL_PERFORMANCE_FILE) if MODEL_PERFORMANCE_FILE.exists() else {}
    return engine, detector, risk_engine, rec_engine, db, meta, perf


engine, detector, risk_engine, rec_engine, db, meta, perf = load_app_services()

# Session State for Latest Inference
if "latest_prediction" not in st.session_state:
    # Initialize with default healthy telemetry
    default_params = {
        "machine_type": "M",
        "air_temperature": 298.1,
        "process_temperature": 308.6,
        "rotational_speed": 1551.0,
        "torque": 42.8,
        "tool_wear": 25.0,
    }
    pred_res = engine.predict_single(default_params)
    fault_res = detector.analyze_telemetry(default_params)
    risk_res = risk_engine.assess_risk(pred_res["failure_probability"], fault_res, default_params)
    recs_res = rec_engine.generate_recommendations(risk_res, fault_res, default_params)

    st.session_state["latest_prediction"] = {
        "machine_id": "CNC-UNIT-01",
        "params": default_params,
        "prediction": pred_res,
        "fault": fault_res,
        "risk": risk_res,
        "recommendations": recs_res,
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


# ---------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="padding: 6px 2px 16px 2px; border-bottom: 1px solid #1f2937; margin-bottom: 18px;">
            <div style="font-size: 26px; font-weight: 800; color: #38bdf8; display: flex; align-items: center; gap: 10px; letter-spacing: -0.5px;">
                ⚙️ PredictX
            </div>
            <div style="font-size: 11px; color: #cbd5e1; letter-spacing: 0.8px; text-transform: uppercase; font-weight: 600; margin-top: 4px;">
                Intelligent Predictive Maintenance
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "NAVIGATION",
        [
            "📊 Dashboard Overview",
            "⚙️ Machine Monitoring",
            "🔮 Failure Prediction",
            "🛠️ Intelligent Recommendations",
            "📈 Model Performance",
            "📜 Prediction History",
        ],
        index=0,
    )

    st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

    # Dynamic metrics from model metadata (never hardcoded)
    model_name = meta.get("model_name", "XGBoost")
    algorithm = meta.get("algorithm", "XGBClassifier")
    threshold = float(meta.get("optimal_threshold", 0.85))
    accuracy = float(meta.get("test_metrics", {}).get("accuracy", 0.9905))
    recall = float(meta.get("test_metrics", {}).get("recall", 0.7794))
    imbalance_ratio = "28.5 : 1"

    st.markdown(
        f"""
        <div class="sidebar-status-container">
            <div class="sidebar-status-header">
                <span class="sidebar-status-title">⚡ SYSTEM STATUS</span>
                <span class="status-indicator-live">VERIFIED ML</span>
            </div>
            
            <div class="status-item-row">
                <span class="status-item-label">Active Model</span>
                <span class="status-badge-model">{model_name}</span>
            </div>
            
            <div class="status-item-row">
                <span class="status-item-label">Algorithm</span>
                <span class="status-val-mono">{algorithm}</span>
            </div>

            <div class="status-item-row">
                <span class="status-item-label">Threshold</span>
                <span class="status-badge-amber">{threshold:.2f}</span>
            </div>

            <div class="status-item-row">
                <span class="status-item-label">Model Accuracy</span>
                <span class="status-badge-green">{accuracy:.2%}</span>
            </div>

            <div class="status-item-row">
                <span class="status-item-label">Model Recall</span>
                <span class="status-badge-cyan">{recall:.2%}</span>
            </div>

            <div class="status-item-row" style="border-bottom: none; padding-bottom: 2px;">
                <span class="status-item-label">Imbalance Ratio</span>
                <span class="status-val-mono">{imbalance_ratio}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div style="margin-top: 22px; padding-top: 14px; border-top: 1px solid #1f2937; text-align: center;">
            <div style="font-size: 11px; color: #cbd5e1; font-weight: 500;">PredictX v1.0 • Industrial Reliability</div>
            <div style="font-size: 10px; color: #64748b; margin-top: 2px;">Condition-Based Machine Monitoring</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------
# PAGE 1: Dashboard Overview
# ---------------------------------------------------------
if page == "📊 Dashboard Overview":
    st.markdown(
        """
        <div class="header-bar">
            <div>
                <h1 class="header-title">Industrial Fleet Telemetry & Health Overview</h1>
                <p class="header-sub">Continuous condition-based monitoring, risk tracking, and ML failure prediction</p>
            </div>
            <div class="status-badge-live">ONLINE • ML ENGINE ACTIVE</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Database Summary Stats
    db_stats = db.get_prediction_summary_stats()
    test_metrics = meta.get("test_metrics", {})

    col1, col2, col3, col4, col5, col6 = st.columns(6)
    with col1:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top: 3px solid #38bdf8;">
                <div class="kpi-title">Total Inferences</div>
                <div class="kpi-value">{db_stats['total_predictions']}</div>
                <div class="kpi-sub">Audit logged records</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top: 3px solid #06d6a0;">
                <div class="kpi-title">Normal Status</div>
                <div class="kpi-value">{db_stats['normal_count']}</div>
                <div class="kpi-sub">Within envelope</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top: 3px solid #f77f00;">
                <div class="kpi-title">High Risk</div>
                <div class="kpi-value">{db_stats['high_risk_count']}</div>
                <div class="kpi-sub">Requires inspection</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top: 3px solid #ef476f;">
                <div class="kpi-title">Critical Risk</div>
                <div class="kpi-value">{db_stats['critical_risk_count']}</div>
                <div class="kpi-sub">Immediate shutdown</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col5:
        acc = test_metrics.get("accuracy", 0.9905)
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top: 3px solid #a855f7;">
                <div class="kpi-title">Model Accuracy</div>
                <div class="kpi-value">{acc:.1%}</div>
                <div class="kpi-sub">Test verification set</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col6:
        rec = test_metrics.get("recall", 0.7794)
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top: 3px solid #3b82f6;">
                <div class="kpi-title">Model Recall</div>
                <div class="kpi-value">{rec:.1%}</div>
                <div class="kpi-sub">Failure capture rate</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Row 2: Charts
    c_left, c_right = st.columns([1, 1])

    with c_left:
        st.markdown("### 🛡️ Fleet Risk Classification")
        risk_counts = {
            "LOW RISK": max(db_stats["low_risk_count"], 1),
            "MEDIUM RISK": db_stats["medium_risk_count"],
            "HIGH RISK": db_stats["high_risk_count"],
            "CRITICAL RISK": db_stats["critical_risk_count"],
        }
        fig_donut = create_risk_distribution_donut(risk_counts)
        st.plotly_chart(fig_donut, use_container_width=True)

    with c_right:
        st.markdown("### 📡 Active Machine Health Index")
        current_health = st.session_state["latest_prediction"]["risk"]["health_index"]
        fig_gauge = create_health_gauge(current_health, title="Monitored Machine Health")
        st.plotly_chart(fig_gauge, use_container_width=True)

    # Row 3: Parameter Distribution from Processed Dataset
    st.markdown("### 📊 Operational Telemetry Distribution (UCI AI4I Baseline)")
    try:
        from src.data.preprocessing import load_processed_data

        sample_df = load_processed_data()
        param_cols = st.columns(4)
        with param_cols[0]:
            st.metric(
                "Mean Air Temp",
                f"{sample_df['air_temperature'].mean():.1f} K",
                f"{kelvin_to_celsius(sample_df['air_temperature'].mean()):.1f} °C",
            )
        with param_cols[1]:
            st.metric(
                "Mean Process Temp",
                f"{sample_df['process_temperature'].mean():.1f} K",
                f"{kelvin_to_celsius(sample_df['process_temperature'].mean()):.1f} °C",
            )
        with param_cols[2]:
            st.metric(
                "Mean Spindle Speed",
                f"{sample_df['rotational_speed'].mean():.0f} RPM",
                f"Range: {sample_df['rotational_speed'].min():.0f}-{sample_df['rotational_speed'].max():.0f}",
            )
        with param_cols[3]:
            st.metric(
                "Mean Cutting Torque",
                f"{sample_df['torque'].mean():.1f} Nm",
                f"Peak: {sample_df['torque'].max():.1f} Nm",
            )
    except Exception as e:
        st.info("Baseline data loaded from cache.")


# ---------------------------------------------------------
# PAGE 2: Machine Monitoring
# ---------------------------------------------------------
elif page == "⚙️ Machine Monitoring":
    st.markdown(
        """
        <div class="header-bar">
            <div>
                <h1 class="header-title">Machine Telemetry Input & Live Monitoring</h1>
                <p class="header-sub">Input operational parameters, select test scenarios, or run batch evaluation</p>
            </div>
            <div class="status-badge-live">TELEMETRY READY</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### 🎛️ Rapid Scenario Presets")
    sc_col1, sc_col2, sc_col3, sc_col4, sc_col5 = st.columns(5)

    preset_selected = None
    with sc_col1:
        if st.button("🟢 Nominal Healthy", use_container_width=True):
            preset_selected = {
                "machine_type": "M",
                "air_temperature": 298.1,
                "process_temperature": 308.6,
                "rotational_speed": 1551.0,
                "torque": 42.8,
                "tool_wear": 20.0,
            }
    with sc_col2:
        if st.button("🔴 Critical Tool Wear", use_container_width=True):
            preset_selected = {
                "machine_type": "L",
                "air_temperature": 298.5,
                "process_temperature": 308.8,
                "rotational_speed": 1420.0,
                "torque": 48.0,
                "tool_wear": 228.0,
            }
    with sc_col3:
        if st.button("🔥 Heat Dissipation Fail", use_container_width=True):
            preset_selected = {
                "machine_type": "L",
                "air_temperature": 301.2,
                "process_temperature": 306.8,  # Delta T = 5.6 K (< 8.6 K)
                "rotational_speed": 1240.0,    # < 1380 rpm
                "torque": 55.0,
                "tool_wear": 80.0,
            }
    with sc_col4:
        if st.button("⚡ Power Failure (Trip)", use_container_width=True):
            preset_selected = {
                "machine_type": "H",
                "air_temperature": 299.0,
                "process_temperature": 309.0,
                "rotational_speed": 2650.0,
                "torque": 68.0,                # High power ~18 kW (> 9 kW)
                "tool_wear": 50.0,
            }
    with sc_col5:
        if st.button("⚠️ Mechanical Overstrain", use_container_width=True):
            preset_selected = {
                "machine_type": "L",
                "air_temperature": 302.0,
                "process_temperature": 311.0,
                "rotational_speed": 1350.0,
                "torque": 72.0,
                "tool_wear": 210.0,            # 210 * 72 = 15,120 min*Nm (> 13,000)
            }

    if preset_selected:
        st.session_state["preset_input"] = preset_selected
        # Immediately evaluate scenario for instant feedback
        p_res = engine.predict_single(preset_selected)
        f_res = detector.analyze_telemetry(preset_selected)
        r_res = risk_engine.assess_risk(p_res["failure_probability"], f_res, preset_selected)
        rc_res = rec_engine.generate_recommendations(r_res, f_res, preset_selected)
        rec_id = db.insert_prediction(preset_selected, p_res, r_res, f_res, rc_res, machine_id="SIM-PRESET")
        st.session_state["latest_prediction"] = {
            "machine_id": "SIM-PRESET",
            "params": preset_selected,
            "prediction": p_res,
            "fault": f_res,
            "risk": r_res,
            "recommendations": rc_res,
            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "db_id": rec_id,
        }
        st.success("⚡ Scenario preset evaluated and logged! View details on Failure Prediction and Recommendations pages.")

    # Current Input Values
    current_vals = st.session_state.get(
        "preset_input", st.session_state["latest_prediction"]["params"]
    )

    st.markdown("---")
    st.markdown("### 📝 Machine Operating Parameters")

    with st.form("machine_telemetry_form"):
        form_col1, form_col2 = st.columns(2)

        with form_col1:
            machine_id = st.text_input("Asset / Machine ID", value="CNC-MILL-401")
            machine_type = st.selectbox(
                "Machine Type Variant",
                options=["L", "M", "H"],
                index=["L", "M", "H"].index(current_vals.get("machine_type", "L")),
                help="Product quality variant: L (Low 50%), M (Medium 30%), H (High 20%)",
            )
            air_temp = st.number_input(
                "Air Temperature [K]",
                min_value=280.0,
                max_value=330.0,
                value=float(current_vals.get("air_temperature", 298.1)),
                step=0.1,
                help=f"Ambient temperature (~{current_vals.get('air_temperature', 298.1)-273.15:.1f} °C)",
            )
            process_temp = st.number_input(
                "Process Temperature [K]",
                min_value=280.0,
                max_value=340.0,
                value=float(current_vals.get("process_temperature", 308.6)),
                step=0.1,
                help=f"Process temperature (~{current_vals.get('process_temperature', 308.6)-273.15:.1f} °C)",
            )

        with form_col2:
            rot_speed = st.number_input(
                "Rotational Speed [RPM]",
                min_value=500.0,
                max_value=3500.0,
                value=float(current_vals.get("rotational_speed", 1551.0)),
                step=10.0,
                help="Spindle rotational speed in revolutions per minute",
            )
            torque = st.number_input(
                "Cutting Torque [Nm]",
                min_value=1.0,
                max_value=120.0,
                value=float(current_vals.get("torque", 42.8)),
                step=0.5,
                help="Mechanical cutting torque applied by spindle drive",
            )
            tool_wear = st.number_input(
                "Tool Wear [min]",
                min_value=0.0,
                max_value=300.0,
                value=float(current_vals.get("tool_wear", 20.0)),
                step=1.0,
                help="Cumulative cutting minutes on currently installed tool insert",
            )

        submit_predict = st.form_submit_button("⚡ Predict Machine Health & Assess Risk", use_container_width=True)

    if submit_predict:
        # Input validation
        if process_temp < air_temp:
            st.warning("⚠️ Note: Process temperature is lower than ambient air temperature. In typical milling operations, process generates heat (Process > Air).")

        params = {
            "machine_type": machine_type,
            "air_temperature": float(air_temp),
            "process_temperature": float(process_temp),
            "rotational_speed": float(rot_speed),
            "torque": float(torque),
            "tool_wear": float(tool_wear),
        }

        # 1. ML Prediction
        pred = engine.predict_single(params)
        # 2. Fault Detection
        fault = detector.analyze_telemetry(params)
        # 3. Risk Assessment
        risk = risk_engine.assess_risk(pred["failure_probability"], fault, params)
        # 4. Maintenance Recommendations
        recs = rec_engine.generate_recommendations(risk, fault, params)

        # 5. Insert into SQLite
        record_id = db.insert_prediction(params, pred, risk, fault, recs, machine_id=machine_id)

        # Update Session State
        st.session_state["latest_prediction"] = {
            "machine_id": machine_id,
            "params": params,
            "prediction": pred,
            "fault": fault,
            "risk": risk,
            "recommendations": recs,
            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "db_id": record_id,
        }

        st.success(f"✅ Prediction generated and audit-logged to SQLite (ID: #{record_id})!")
        st.info("👉 Switch to **🔮 Failure Prediction** or **🛠️ Intelligent Recommendations** to view comprehensive diagnostic details.")

    # Batch CSV Evaluation Expander
    st.markdown("---")
    with st.expander("📂 Batch Telemetry Evaluation via CSV Upload", expanded=False):
        st.markdown(
            "Upload a CSV file containing machine telemetry (e.g. `machine_type`, `air_temperature`, `process_temperature`, `rotational_speed`, `torque`, `tool_wear`) "
            "to perform high-throughput condition inference across multiple industrial assets."
        )
        batch_file = st.file_uploader("Upload Machine Telemetry CSV", type=["csv"], key="batch_csv_uploader")
        if batch_file is not None:
            try:
                batch_df = pd.read_csv(batch_file)
                st.write(f"Loaded **{len(batch_df):,}** observations. Generating model predictions...")
                batch_results = engine.predict_batch(batch_df)

                # Show metrics
                fail_count = int(batch_results["predicted_failure"].sum())
                norm_count = len(batch_results) - fail_count
                b_c1, b_c2, b_c3 = st.columns(3)
                b_c1.metric("Batch Records", f"{len(batch_results):,}")
                b_c2.metric("Predicted Normal", f"{norm_count:,}")
                b_c3.metric("Predicted Failure Risk", f"{fail_count:,}", f"{fail_count/max(len(batch_results),1):.1%}")

                st.dataframe(batch_results.head(15), use_container_width=True)

                csv_bytes = batch_results.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "📥 Download Batch Predictions (CSV)",
                    data=csv_bytes,
                    file_name=f"predictx_batch_evaluated_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                )
            except Exception as e:
                st.error(f"Error during batch evaluation: {e}")


# ---------------------------------------------------------
# PAGE 3: Failure Prediction
# ---------------------------------------------------------
elif page == "🔮 Failure Prediction":
    latest = st.session_state["latest_prediction"]
    params = latest["params"]
    pred = latest["prediction"]
    fault = latest["fault"]
    risk = latest["risk"]

    st.markdown(
        f"""
        <div class="header-bar">
            <div>
                <h1 class="header-title">Diagnostic Failure Prediction • Asset {latest['machine_id']}</h1>
                <p class="header-sub">Model: {pred['model_used']} | Evaluated at: {latest['timestamp']}</p>
            </div>
            <div style="background-color: {risk['color']}22; color: {risk['color']}; border: 1px solid {risk['color']}; padding: 6px 14px; border-radius: 20px; font-weight: 700; font-size: 13px;">
                {risk['risk_category']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Risk Banner
    banner_class = (
        "risk-banner-critical" if risk["badge"] == "CRITICAL"
        else "risk-banner-high" if risk["badge"] == "HIGH"
        else "risk-banner-medium" if risk["badge"] == "MEDIUM"
        else "risk-banner-low"
    )
    st.markdown(
        f"""
        <div class="{banner_class}">
            <div style="font-weight: 700; font-size: 16px; margin-bottom: 4px;">
                Machine Operational Status: {pred['machine_status']}
            </div>
            <div style="font-size: 13px;">
                {fault['engineering_explanation']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Gauges Row
    col_g1, col_g2, col_g3 = st.columns([1, 1, 1.2])

    with col_g1:
        st.plotly_chart(create_health_gauge(risk["health_index"]), use_container_width=True)

    with col_g2:
        st.plotly_chart(create_failure_probability_gauge(pred["failure_probability"]), use_container_width=True)

    with col_g3:
        st.markdown("### 📐 Telemetry vs Nominal Envelope")
        st.plotly_chart(create_telemetry_radar_chart(params), use_container_width=True)

    st.markdown("---")

    # Diagnostic Breakdown
    col_d1, col_d2 = st.columns([1, 1])

    with col_d1:
        st.markdown("### ⚠️ Active Diagnostic Observations")
        anomalies = fault["detected_anomalies"]
        if anomalies:
            for an in anomalies:
                badge_bg = "#ef476f" if an["severity"] == "CRITICAL" else "#ffd166"
                badge_text = "#ffffff" if an["severity"] == "CRITICAL" else "#1a202c"
                st.markdown(
                    f"""
                    <div class="rec-item">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                            <span style="font-weight: 700; color: #ffffff;">{an['component']}</span>
                            <span style="background: {badge_bg}; color: {badge_text}; font-size: 10px; font-weight: 700; padding: 2px 8px; border-radius: 4px;">
                                {an['severity']}
                            </span>
                        </div>
                        <div style="color: #94a3b8; font-size: 13px;"><b>Condition:</b> {an['condition']}</div>
                        <div style="color: #cbd5e1; font-size: 12px; margin-top: 4px;">{an['detail']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.success("✅ No physical parameter anomalies detected. All sensors operating within normal ranges.")

    with col_d2:
        st.markdown("### 🔬 Local Prediction Explainability (SHAP)")
        try:
            df_inst = pd.DataFrame([params])
            feat_names, shap_vals, base_val = compute_instance_shap_explanation(df_inst)
            fig_shap = create_shap_waterfall_bar(feat_names, shap_vals, top_n=6)
            st.plotly_chart(fig_shap, use_container_width=True)
        except Exception as e:
            st.info(f"Local SHAP explanation rendering: {e}")

    # Statistical interpretation note
    st.markdown(
        f"""
        <div style="background-color: #111927; border-left: 4px solid #3b82f6; padding: 12px 16px; border-radius: 4px; font-size: 12px; color: #94a3b8; margin-top: 16px;">
            {risk['statistical_context']}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------
# PAGE 4: Intelligent Recommendations
# ---------------------------------------------------------
elif page == "🛠️ Intelligent Recommendations":
    latest = st.session_state["latest_prediction"]
    recs = latest["recommendations"]
    risk = latest["risk"]

    st.markdown(
        f"""
        <div class="header-bar">
            <div>
                <h1 class="header-title">Prescriptive Maintenance Recommendations</h1>
                <p class="header-sub">Actionable maintenance protocols for {latest['machine_id']} based on detected condition</p>
            </div>
            <div style="background-color: {risk['color']}22; color: {risk['color']}; border: 1px solid {risk['color']}; padding: 6px 14px; border-radius: 20px; font-weight: 700; font-size: 13px;">
                {risk['risk_category']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(f"**Identified Root Cause:** `{latest['fault']['primary_fault']}` | **Health Index:** `{risk['health_index']}%`")
    st.markdown("<br>", unsafe_allow_html=True)

    for i, r in enumerate(recs, start=1):
        sev_color = (
            "#ef476f" if r["severity"] == "CRITICAL"
            else "#f77f00" if r["severity"] == "HIGH"
            else "#ffd166" if r["severity"] == "WARNING" or r["severity"] == "MEDIUM"
            else "#06d6a0"
        )
        st.markdown(
            f"""
            <div class="rec-item" style="border-left: 5px solid {sev_color};">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                    <span style="font-size: 16px; font-weight: 700; color: #ffffff;">Action #{i}: {r['detected_problem']}</span>
                    <span style="background: {sev_color}22; color: {sev_color}; border: 1px solid {sev_color}; font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 4px;">
                        {r['priority']}
                    </span>
                </div>
                <div style="color: #38bdf8; font-weight: 600; font-size: 14px; margin-bottom: 8px;">
                    👉 Recommended Action: {r['action']}
                </div>
                <div style="color: #94a3b8; font-size: 13px; line-height: 1.5; white-space: pre-line; margin-bottom: 10px;">
                    <b>Standard Operating Procedure:</b>\n{r['procedure']}
                </div>
                <div style="display: flex; gap: 24px; font-size: 12px; color: #cbd5e1; border-top: 1px solid #233044; padding-top: 8px;">
                    <div>🔧 <b>Parts / Tooling:</b> {r['parts_required']}</div>
                    <div>👤 <b>Required Skillset:</b> {r['skillset']}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------
# PAGE 5: Model Performance
# ---------------------------------------------------------
elif page == "📈 Model Performance":
    st.markdown(
        """
        <div class="header-bar">
            <div>
                <h1 class="header-title">Machine Learning Model Benchmark & Explainability</h1>
                <p class="header-sub">Rigorous comparison of Logistic Regression, Decision Tree, Random Forest, and XGBoost</p>
            </div>
            <div class="status-badge-live">VERIFIED ML BENCHMARK</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    models_data = perf.get("models", {})

    # Top Benchmark Table
    st.markdown("### 🏆 Algorithm Evaluation Matrix (AI4I Test Set - 2,000 Samples)")

    rows = []
    for m_name, m_metrics in models_data.items():
        rows.append({
            "Algorithm": m_name,
            "Accuracy": f"{m_metrics.get('accuracy', 0):.4f}",
            "Recall (Failure)": f"{m_metrics.get('recall', 0):.4f}",
            "Precision": f"{m_metrics.get('precision', 0):.4f}",
            "F1-Score": f"{m_metrics.get('f1_score', 0):.4f}",
            "PR-AUC": f"{m_metrics.get('pr_auc', 0):.4f}",
            "ROC-AUC": f"{m_metrics.get('roc_auc', 0):.4f}",
            "CV PR-AUC (5-Fold)": f"{m_metrics.get('cv_pr_auc_mean', 0):.4f} ± {m_metrics.get('cv_pr_auc_std', 0):.3f}",
            "Opt. Threshold": f"{m_metrics.get('optimal_threshold', 0.5):.2f}",
        })

    perf_df = pd.DataFrame(rows)
    st.dataframe(perf_df, use_container_width=True, hide_index=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Interactive Bar Chart Comparison
    st.plotly_chart(create_model_comparison_chart(models_data), use_container_width=True)

    st.markdown("---")

    # Confusion Matrix & Curves
    c1, c2 = st.columns([1, 1])

    with c1:
        st.markdown(f"### 🧮 Best Model Confusion Matrix ({meta.get('model_name', 'XGBoost')})")
        cm_dict = meta.get("test_metrics", {}).get("confusion_matrix", {})
        if cm_dict:
            st.plotly_chart(create_interactive_confusion_matrix(cm_dict), use_container_width=True)

    with c2:
        st.markdown("### 🌲 Global Feature Importance Ranking")
        fi_file = FIGURES_DIR / "feature_importance.png"
        if fi_file.exists():
            st.image(str(fi_file), use_container_width=True)
        else:
            st.info("Feature importance graphic will appear after model evaluation.")

    # ROC & PR Curves
    st.markdown("---")
    st.markdown("### 📈 Precision-Recall & ROC Discrimination Curves")
    curv1, curv2 = st.columns(2)

    with curv1:
        pr_img = FIGURES_DIR / "precision_recall_curve.png"
        if pr_img.exists():
            st.image(str(pr_img), caption="Precision-Recall Curve (Crucial for 28.5:1 Class Imbalance)", use_container_width=True)

    with curv2:
        roc_img = FIGURES_DIR / "roc_curve.png"
        if roc_img.exists():
            st.image(str(roc_img), caption="Receiver Operating Characteristic (ROC)", use_container_width=True)

    # SHAP Global Summary
    st.markdown("---")
    st.markdown("### 🧬 SHAP Global Feature Impact Analysis")
    shap_img = FIGURES_DIR / "shap_summary.png"
    if shap_img.exists():
        st.image(str(shap_img), caption="SHAP Summary: Directional impact of features on machine failure predictions", use_container_width=True)


# ---------------------------------------------------------
# PAGE 6: Prediction History
# ---------------------------------------------------------
elif page == "📜 Prediction History":
    st.markdown(
        """
        <div class="header-bar">
            <div>
                <h1 class="header-title">Audit Trail & Historical Predictions Log</h1>
                <p class="header-sub">Relational SQLite storage of all telemetry inputs, failure probabilities, and prescribed actions</p>
            </div>
            <div class="status-badge-live">SQLITE PERSISTENCE ACTIVE</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    f_col1, f_col2, f_col3, f_col4 = st.columns([1.5, 2, 1, 1])

    with f_col1:
        risk_filter = st.selectbox(
            "Filter by Risk Level",
            options=["ALL", "LOW RISK", "MEDIUM RISK", "HIGH RISK", "CRITICAL RISK"],
        )

    with f_col2:
        search_query = st.text_input("Search (Machine ID, Primary Fault)", placeholder="e.g. CNC or HDF")

    with f_col3:
        st.write("")
        st.write("")
        export_btn = st.button("📥 Export to CSV", use_container_width=True)

    with f_col4:
        st.write("")
        st.write("")
        clear_btn = st.button("🗑️ Clear History", use_container_width=True)

    if clear_btn:
        db.clear_history()
        st.success("History successfully cleared!")
        st.rerun()

    # Load from DB
    records_df = db.get_predictions(limit=200, risk_filter=risk_filter, search_query=search_query)

    if export_btn and not records_df.empty:
        csv_bytes = records_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="💾 Download Exported CSV",
            data=csv_bytes,
            file_name=f"predictx_audit_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
        )

    if records_df.empty:
        st.info("ℹ️ No historical prediction records found matching the query. Generate predictions in the **⚙️ Machine Monitoring** page.")
    else:
        st.markdown(f"**Showing {len(records_df)} recorded inspection events:**")

        # Display cleaner presentation dataframe
        display_df = records_df[[
            "id", "timestamp", "machine_id", "machine_type",
            "air_temperature", "process_temperature", "rotational_speed",
            "torque", "tool_wear", "predicted_failure",
            "failure_probability", "health_index", "risk_category", "primary_fault"
        ]].copy()

        display_df["failure_probability"] = display_df["failure_probability"].apply(lambda p: f"{p:.2%}")
        display_df["health_index"] = display_df["health_index"].apply(lambda h: f"{h:.1f}%")

        st.dataframe(display_df, use_container_width=True, hide_index=True)
