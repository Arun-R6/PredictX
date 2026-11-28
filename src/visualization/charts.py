"""
PredictX - Interactive Visualization & Charting Module
High-performance Plotly visual components for industrial telemetry,
health gauges, risk distributions, model benchmarking, and SHAP explainability.
"""

import sys
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# Add project root to sys.path
current_file = Path(__file__).resolve()
project_root = current_file.parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# Industrial Theme Color Palette
NAVY_BG = "#0b132b"
CARD_BG = "#1c2541"
ACCENT_BLUE = "#48cae4"
GREEN_HEALTHY = "#06d6a0"
AMBER_WARNING = "#ffd166"
ORANGE_HIGH = "#f77f00"
RED_CRITICAL = "#ef476f"
TEXT_COLOR = "#edf2f4"
GRID_COLOR = "rgba(255, 255, 255, 0.1)"


def create_health_gauge(
    health_index: float, title: str = "Machine Health Index"
) -> go.Figure:
    """
    Renders an industrial radial gauge chart displaying Machine Health Index (0-100%).
    """
    if health_index >= 80:
        bar_color = GREEN_HEALTHY
    elif health_index >= 60:
        bar_color = AMBER_WARNING
    elif health_index >= 35:
        bar_color = ORANGE_HIGH
    else:
        bar_color = RED_CRITICAL

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=health_index,
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": title, "font": {"size": 18, "color": TEXT_COLOR}},
            number={"suffix": "%", "font": {"size": 36, "color": bar_color}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": TEXT_COLOR},
                "bar": {"color": bar_color, "thickness": 0.25},
                "bgcolor": CARD_BG,
                "borderwidth": 1,
                "bordercolor": "rgba(255,255,255,0.2)",
                "steps": [
                    {"range": [0, 35], "color": "rgba(239, 71, 111, 0.25)"},
                    {"range": [35, 60], "color": "rgba(247, 127, 0, 0.25)"},
                    {"range": [60, 80], "color": "rgba(255, 209, 102, 0.25)"},
                    {"range": [80, 100], "color": "rgba(6, 214, 160, 0.25)"},
                ],
                "threshold": {
                    "line": {"color": RED_CRITICAL, "width": 4},
                    "thickness": 0.75,
                    "value": 35,
                },
            },
        )
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": TEXT_COLOR, "family": "Arial"},
        height=260,
        margin=dict(l=25, r=25, t=40, b=25),
    )
    return fig


def create_failure_probability_gauge(probability: float) -> go.Figure:
    """
    Renders an industrial radial gauge for model predicted failure probability (0-100%).
    """
    pct = probability * 100.0
    if pct < 20:
        bar_color = GREEN_HEALTHY
    elif pct < 50:
        bar_color = AMBER_WARNING
    elif pct < 75:
        bar_color = ORANGE_HIGH
    else:
        bar_color = RED_CRITICAL

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": "Failure Probability", "font": {"size": 18, "color": TEXT_COLOR}},
            number={"suffix": "%", "font": {"size": 36, "color": bar_color}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": TEXT_COLOR},
                "bar": {"color": bar_color, "thickness": 0.25},
                "bgcolor": CARD_BG,
                "borderwidth": 1,
                "bordercolor": "rgba(255,255,255,0.2)",
                "steps": [
                    {"range": [0, 20], "color": "rgba(6, 214, 160, 0.25)"},
                    {"range": [20, 50], "color": "rgba(255, 209, 102, 0.25)"},
                    {"range": [50, 75], "color": "rgba(247, 127, 0, 0.25)"},
                    {"range": [75, 100], "color": "rgba(239, 71, 111, 0.25)"},
                ],
            },
        )
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": TEXT_COLOR, "family": "Arial"},
        height=260,
        margin=dict(l=25, r=25, t=40, b=25),
    )
    return fig


def create_telemetry_radar_chart(params: Dict[str, Any]) -> go.Figure:
    """
    Renders a radar chart normalizing operating telemetry against maximum operational limits.
    """
    # Nominal ranges for normalization
    # Air Temp (295 - 305 K) -> norm
    # Process Temp (305 - 315 K) -> norm
    # Rotational Speed (1200 - 2800 RPM)
    # Torque (10 - 80 Nm)
    # Tool Wear (0 - 250 min)
    categories = [
        "Air Temp (K)",
        "Process Temp (K)",
        "Spindle Speed (RPM)",
        "Torque (Nm)",
        "Tool Wear (min)",
    ]

    # Normalize to 0-100 scale for radar visualization
    air_val = min(100, max(0, (float(params.get("air_temperature", 300)) - 295) / 10 * 100))
    proc_val = min(100, max(0, (float(params.get("process_temperature", 310)) - 305) / 10 * 100))
    speed_val = min(100, max(0, (float(params.get("rotational_speed", 1500)) - 1000) / 1800 * 100))
    torque_val = min(100, max(0, (float(params.get("torque", 40)) - 10) / 70 * 100))
    wear_val = min(100, max(0, float(params.get("tool_wear", 0)) / 250 * 100))

    values = [air_val, proc_val, speed_val, torque_val, wear_val]
    # Close the loop
    values.append(values[0])
    cats = categories + [categories[0]]

    fig = go.Figure()

    # Nominal envelope baseline
    fig.add_trace(
        go.Scatterpolar(
            r=[50, 50, 50, 50, 50, 50],
            theta=cats,
            fill="toself",
            name="Nominal Baseline",
            line=dict(color="#48cae4", dash="dash"),
            fillcolor="rgba(72, 202, 228, 0.15)",
        )
    )

    # Current telemetry
    fig.add_trace(
        go.Scatterpolar(
            r=values,
            theta=cats,
            fill="toself",
            name="Current Machine Telemetry",
            line=dict(color="#00f5d4", width=2.5),
            fillcolor="rgba(0, 245, 212, 0.3)",
        )
    )

    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], color="#a0aec0", gridcolor=GRID_COLOR),
            angularaxis=dict(color=TEXT_COLOR, gridcolor=GRID_COLOR),
            bgcolor=CARD_BG,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT_COLOR),
        height=320,
        margin=dict(l=35, r=35, t=35, b=35),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5),
    )
    return fig


def create_risk_distribution_donut(risk_counts: Dict[str, int]) -> go.Figure:
    """
    Renders an industrial donut chart for fleet risk category breakdown.
    """
    labels = list(risk_counts.keys())
    values = list(risk_counts.values())

    color_map = {
        "LOW RISK": GREEN_HEALTHY,
        "MEDIUM RISK": AMBER_WARNING,
        "HIGH RISK": ORANGE_HIGH,
        "CRITICAL RISK": RED_CRITICAL,
    }
    colors = [color_map.get(lbl, "#0077b6") for lbl in labels]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.6,
                marker=dict(colors=colors, line=dict(color=CARD_BG, width=2)),
                textinfo="label+percent",
                hoverinfo="label+value+percent",
            )
        ]
    )

    fig.update_layout(
        title={"text": "Fleet Risk Distribution", "font": {"size": 16, "color": TEXT_COLOR}},
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": TEXT_COLOR},
        height=300,
        margin=dict(l=20, r=20, t=40, b=20),
        showlegend=False,
    )
    return fig


def create_model_comparison_chart(benchmark_data: Dict[str, Dict[str, Any]]) -> go.Figure:
    """
    Renders a grouped bar chart comparing all 4 ML models across key metrics.
    """
    models = list(benchmark_data.keys())
    metrics = ["pr_auc", "f1_score", "recall", "precision", "roc_auc", "accuracy"]
    metric_labels = ["PR-AUC", "F1-Score", "Recall", "Precision", "ROC-AUC", "Accuracy"]

    fig = go.Figure()
    palette = ["#00f5d4", "#00bbf9", "#fee440", "#f15bb5", "#9b5de5", "#ffffff"]

    for i, (m_key, m_label) in enumerate(zip(metrics, metric_labels)):
        vals = [benchmark_data[m].get(m_key, 0.0) for m in models]
        fig.add_trace(
            go.Bar(
                name=m_label,
                x=models,
                y=vals,
                marker_color=palette[i % len(palette)],
                text=[f"{v:.3f}" for v in vals],
                textposition="auto",
            )
        )

    fig.update_layout(
        barmode="group",
        title={"text": "Model Performance Benchmark Comparison", "font": {"size": 16, "color": TEXT_COLOR}},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=CARD_BG,
        font={"color": TEXT_COLOR},
        yaxis=dict(range=[0, 1.05], gridcolor=GRID_COLOR),
        xaxis=dict(gridcolor=GRID_COLOR),
        height=360,
        margin=dict(l=20, r=20, t=50, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
    )
    return fig


def create_interactive_confusion_matrix(cm_dict: Dict[str, int]) -> go.Figure:
    """
    Renders an interactive Plotly confusion matrix heatmap.
    """
    tn = cm_dict.get("true_negatives", 0)
    fp = cm_dict.get("false_positives", 0)
    fn = cm_dict.get("false_negatives", 0)
    tp = cm_dict.get("true_positives", 0)

    z = [[tn, fp], [fn, tp]]
    x = ["Predicted Normal (0)", "Predicted Failure (1)"]
    y = ["Actual Normal (0)", "Actual Failure (1)"]

    annotations = []
    for i, row in enumerate(z):
        for j, val in enumerate(row):
            label = "TN" if i == 0 and j == 0 else "FP" if i == 0 and j == 1 else "FN" if i == 1 and j == 0 else "TP"
            annotations.append(
                dict(
                    x=x[j],
                    y=y[i],
                    text=f"<b>{val}</b><br>({label})",
                    font=dict(color=TEXT_COLOR, size=15),
                    showarrow=False,
                )
            )

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=x,
            y=y,
            colorscale=[[0, "#1c2541"], [0.5, "#0077b6"], [1, "#00f5d4"]],
            showscale=False,
        )
    )

    fig.update_layout(
        annotations=annotations,
        title={"text": "Confusion Matrix Heatmap", "font": {"size": 16, "color": TEXT_COLOR}},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": TEXT_COLOR},
        height=320,
        margin=dict(l=40, r=40, t=50, b=40),
    )
    return fig


def create_shap_waterfall_bar(
    feature_names: List[str], shap_values: np.ndarray, top_n: int = 8
) -> go.Figure:
    """
    Renders a bar chart showing the top positive and negative SHAP contributions
    for a single prediction instance.
    """
    # Sort by absolute SHAP impact
    indices = np.argsort(np.abs(shap_values))[-top_n:]
    top_feats = [feature_names[i] for i in indices]
    top_vals = [float(shap_values[i]) for i in indices]

    colors = [RED_CRITICAL if v > 0 else GREEN_HEALTHY for v in top_vals]

    fig = go.Figure(
        go.Bar(
            x=top_vals,
            y=top_feats,
            orientation="h",
            marker=dict(color=colors),
            text=[f"{v:+.3f}" for v in top_vals],
            textposition="auto",
        )
    )

    fig.update_layout(
        title={
            "text": "SHAP Local Feature Contributions (Red = Increases Failure Risk, Green = Reduces)",
            "font": {"size": 14, "color": TEXT_COLOR},
        },
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=CARD_BG,
        font={"color": TEXT_COLOR},
        xaxis=dict(gridcolor=GRID_COLOR, zeroline=True, zerolinecolor="#ffffff"),
        yaxis=dict(gridcolor=GRID_COLOR),
        height=320,
        margin=dict(l=40, r=40, t=50, b=30),
    )
    return fig
