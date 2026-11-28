# PredictX: Intelligent Predictive Maintenance System Using Machine Learning

[![Python Version](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![Machine Learning](https://img.shields.io/badge/ML-Scikit--Learn%20%7C%20XGBoost-orange.svg)](https://xgboost.readthedocs.io/)
[![Explainability](https://img.shields.io/badge/XAI-SHAP-brightgreen.svg)](https://shap.readthedocs.io/)
[![Database](https://img.shields.io/badge/Storage-SQLite3-003B57.svg)](https://www.sqlite.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

PredictX is an end-to-end industrial Machine Learning solution engineered to continuously analyze machine telemetry, forecast mechanical failure risks before breakdowns occur, isolate root-cause anomalies, and prescribe context-aware maintenance procedures.

---

## 1. Project Introduction

In modern manufacturing, unexpected equipment downtime costs global industries hundreds of billions of dollars annually. Traditional maintenance strategies oscillate between:
- **Reactive Maintenance (Run-to-Failure):** Results in catastrophic mechanical damage, long lead-time component replacements, and unscheduled plant outages.
- **Preventive Maintenance (Calendar-Based):** Often leads to premature replacement of healthy components and unnecessary labor expenditure.

**PredictX** delivers **Condition-Based Predictive Maintenance (PdM)**. By learning the physical and thermodynamic signatures that precede failure, PredictX accurately classifies machine operating risk and generates targeted work orders for maintenance crews.

---

## 2. Problem Statement

Industrial milling machines operate under variable thermal and mechanical loads. Physical degradation manifests across multiple interconnected domains:
- Thermal breakdown from inadequate convective heat dissipation ($\Delta T < 8.6\text{ K}$)
- Spindle motor electrical failure caused by extreme overload or stalling
- Mechanical fatigue and overstrain from high-torque cutting on worn tools
- Gradual tool flank wear leading to tool failure ($>200\text{ min}$)

Standard SCADA alarm thresholds trigger only after damage has occurred. PredictX bridges this gap by forecasting failures before physical limits are breached.

---

## 3. Objectives

1. Ingest, clean, and validate 10,000 real-world industrial machine observations from the AI4I 2020 benchmark.
2. Formulate physics-informed features without causing target leakage (strictly isolating failure mode labels from predictive inputs).
3. Train, calibrate, and benchmark 4 algorithms under severe class imbalance (~28.5:1 ratio):
   - Logistic Regression
   - Decision Tree Classifier
   - Random Forest Classifier
   - XGBoost Classifier
4. Optimize decision thresholds prioritizing **PR-AUC, Recall, and F1-score**.
5. Build an intelligent diagnosis and prescriptive maintenance engine providing root cause isolation and standard operating procedures (SOPs).
6. Provide local and global model explainability using SHAP (SHapley Additive exPlanations).
7. Deploy an industrial-grade, dark-navy Streamlit dashboard integrated with SQLite audit persistence.

---

## 4. Proposed Solution

PredictX implements a layered industrial architecture:

```mermaid
flowchart LR
    A["Raw Telemetry (UCI AI4I)"] --> B["Data Preprocessing & Validation"]
    B --> C["Physics Feature Engineering"]
    C --> D["ML Pipeline (XGBoost / Random Forest)"]
    D --> E["Domain Intelligence Engine"]
    E --> F1["Health Index (0-100%)"]
    E --> F2["Risk Tiers (Low/Med/High/Critical)"]
    E --> F3["Prescriptive SOP Recommendations"]
    D --> G["SHAP Explainability"]
    E --> H[("SQLite Audit DB")]
    D & E & G --> I["Streamlit Industrial Dashboard"]
```

---

## 5. Technology Stack

- **Core Runtime:** Python 3.11 / 3.12
- **Data Manipulation:** Pandas, NumPy
- **Machine Learning & Pipeline:** Scikit-learn, XGBoost, Joblib
- **Explainable AI (XAI):** SHAP
- **Visualization:** Plotly Graph Objects, Seaborn, Matplotlib
- **Web Application & UI/UX:** Streamlit
- **Persistence & Audit:** SQLite3
- **Testing Framework:** Pytest

---

## 6. System Architecture

The project is structured according to strict separation of concerns:
- **Configuration Layer (`config/`):** Centralizes constants, file paths, and physical threshold baselines.
- **Data Layer (`src/data/`):** Handles automated ingestion from UCI, schema verification, cleaning, and stratified splitting.
- **Feature Engineering Layer (`src/features/`):** Computes domain physics features within scikit-learn transformers.
- **Modeling Layer (`src/models/`):** Encapsulates training, 5-fold cross validation, threshold tuning, inference, and serialization.
- **Domain Intelligence Layer (`src/intelligence/`):** Evaluates thermal and mechanical faults, computes asset health index, and outputs prescriptive maintenance actions.
- **Persistence Layer (`src/database/`):** Relational storage of telemetry, inference probabilities, and maintenance logs.
- **Presentation Layer (`app.py`, `src/visualization/`):** Industrial responsive dashboard.

---

## 7. Project Folder Structure

```
PredictX/
│
├── app.py                             # Main Streamlit Dashboard Application
├── requirements.txt                   # Production dependencies
├── README.md                          # Comprehensive documentation
├── .gitignore                         # Version control exclusions
│
├── config/
│   └── config.py                      # Global paths, features, limits & thresholds
│
├── data/
│   ├── raw/
│   │   └── ai4i2020.csv               # Downloaded UCI AI4I 2020 raw dataset
│   ├── processed/
│   │   ├── processed_data.csv         # Standardized, cleaned dataset
│   │   ├── train_data.csv             # 80% Stratified Training split (8,000 samples)
│   │   └── test_data.csv              # 20% Stratified Testing split (2,000 samples)
│   └── predictx.db                    # Relational SQLite database for audit records
│
├── notebooks/
│   ├── 01_data_understanding.ipynb    # Data exploration & class imbalance analysis
│   ├── 02_data_preprocessing.ipynb    # Cleaning & stratified train/test split
│   ├── 03_exploratory_data_analysis.ipynb # Visual distributions & correlations
│   ├── 04_feature_engineering.ipynb   # Physics features & leakage prevention
│   ├── 05_model_training.ipynb        # 4-algorithm benchmark & tuning
│   └── 06_model_evaluation.ipynb      # Confusion matrix, ROC, PR & SHAP
│
├── src/
│   ├── data/
│   │   ├── load_data.py               # Automated UCI dataset downloader
│   │   └── preprocessing.py           # Pipeline for cleaning & stratified splitting
│   │
│   ├── features/
│   │   └── feature_engineering.py     # PhysicsFeatureEngineer transformer
│   │
│   ├── models/
│   │   ├── train_model.py             # Model training & benchmark selector
│   │   ├── evaluate_model.py          # Figure generator & SHAP analysis
│   │   ├── predict.py                 # Production inference engine
│   │   └── model_utils.py             # PR-AUC, metrics & threshold optimizer
│   │
│   ├── intelligence/
│   │   ├── fault_detection.py         # Physical fault modes (TWF, HDF, PWF, OSF)
│   │   ├── risk_assessment.py         # Health index (0-100%) & risk tiers
│   │   └── maintenance_recommendations.py # Prescriptive SOP generator
│   │
│   ├── database/
│   │   └── db_manager.py              # SQLite CRUD, filtering & CSV export
│   │
│   └── visualization/
│       └── charts.py                  # Plotly gauges, radars, heatmaps & donuts
│
├── models/
│   ├── predictive_maintenance_model.pkl # Serialized production pipeline
│   └── model_metadata.json            # Model specifications & test metrics
│
├── reports/
│   ├── figures/                       # Publication-ready plots
│   │   ├── confusion_matrix.png
│   │   ├── feature_importance.png
│   │   ├── precision_recall_curve.png
│   │   ├── roc_curve.png
│   │   └── shap_summary.png
│   └── model_performance.json         # Complete benchmark metrics
│
├── tests/
│   ├── test_preprocessing.py          # Data pipeline unit tests
│   ├── test_prediction.py             # Inference & pipeline unit tests
│   └── test_recommendations.py        # Fault, risk, recommendations & DB tests
│
└── utils/
    └── helpers.py                     # Logging, JSON IO, and mathematical helpers
```

---

## 8. Machine Learning Algorithms & Benchmark

All models were evaluated on the held-out test set ($N=2,000$ samples) with stratified class distribution (3.40% failure rate):

| Algorithm | Accuracy | Recall | Precision | F1-Score | PR-AUC | ROC-AUC | Optimal Threshold |
|---|---|---|---|---|---|---|---|
| **XGBoost (Best)** | **99.05%** | **77.94%** | **92.98%** | **0.8480** | **0.8852** | **0.9793** | **0.85** |
| **Random Forest** | 99.10% | 79.41% | 94.74% | 0.8640 | 0.8675 | 0.9711 | 0.85 |
| **Decision Tree** | 98.35% | 82.35% | 72.73% | 0.7724 | 0.8235 | 0.9100 | 0.85 |
| **Logistic Regression** | 94.00% | 67.65% | 38.33% | 0.4894 | 0.4186 | 0.9387 | 0.85 |

### Zero Target Leakage Guarantee
The AI4I dataset contains individual failure modes:
- `TWF` (Tool Wear Failure)
- `HDF` (Heat Dissipation Failure)
- `PWF` (Power Failure)
- `OSF` (Overstrain Failure)
- `RNF` (Random Failure)

These columns are **strictly excluded** from training input features. Predictions rely exclusively on operational sensor readings and derived physics interactions.

---

## 9. Dataset Description

- **Source:** [UCI Machine Learning Repository — AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i)
- **Observations:** 10,000 synthetic instances reflecting real milling machines.
- **Features Used:**
  - `machine_type`: Product variant (L = 50%, M = 30%, H = 20%)
  - `air_temperature`: Ambient air temperature in Kelvin [K]
  - `process_temperature`: Process temperature in Kelvin [K]
  - `rotational_speed`: Spindle rotational speed in revolutions per minute [RPM]
  - `torque`: Cutting resistance in Newton-meters [Nm]
  - `tool_wear`: Cumulative tool operation duration in minutes [min]
- **Engineered Features:**
  - Temperature Difference ($\Delta T = T_{\text{process}} - T_{\text{air}}$)
  - Mechanical Power ($P = \text{Torque} \times \omega$)
  - Overstrain Indicator ($\text{Tool Wear} \times \text{Torque}$)
  - Temperature Ratio & Specific Torque-Speed Ratio

---

## 10. Installation Instructions

### Prerequisites
- Python 3.11 or 3.12 installed
- Git installed (optional)

### Setup Steps
```bash
# 1. Clone or navigate to the project directory
cd D:\PredictX

# 2. Install required dependencies
pip install -r requirements.txt
```

---

## 11. How to Run the Application

### 1. Launch the Streamlit Industrial Dashboard
```bash
python -m streamlit run app.py
```
Open your browser at `http://localhost:8501`.

### 2. Run the Test Suite
To verify all unit tests:
```bash
python -m pytest tests/ -v
```

### 3. Re-train Models (Optional)
If you wish to re-execute the training benchmark:
```bash
python src/models/train_model.py
```

### 4. Regenerate Evaluation Graphics & SHAP (Optional)
```bash
python src/models/evaluate_model.py
```

---

## 12. Application Pages & Features

1. **📊 Dashboard Overview:**
   - Real-time fleet KPI metrics (Total inferences, normal vs high/critical risk count).
   - Dynamic asset Health Index gauge.
   - Fleet risk distribution donut chart.
   - Baseline statistical ranges for cutting parameters.
2. **⚙️ Machine Monitoring:**
   - Parameter input form with interactive validation.
   - Rapid industrial scenario presets: *Nominal Healthy, Critical Tool Wear, Heat Dissipation Failure, Power Failure Trip, Mechanical Overstrain*.
   - Live prediction triggering with SQLite audit logging.
3. **🔮 Failure Prediction:**
   - Health Index radial gauge (0-100%).
   - Model failure probability gauge (0-100%).
   - Real-time telemetry radar comparison against safe envelope.
   - Active diagnostic anomaly observations.
   - Local SHAP waterfall bar chart explaining top feature influences.
4. **🛠️ Intelligent Recommendations:**
   - Prescriptive maintenance protocols ranked by urgency (P1 Immediate to P4 Routine).
   - Detailed Standard Operating Procedures (SOPs).
   - Required replacement tooling, parts, and technician skillset.
5. **📈 Model Performance:**
   - Complete 4-model evaluation table across 8 metrics.
   - Interactive Plotly model comparison bar chart.
   - Interactive confusion matrix heatmap.
   - ROC Curve and Precision-Recall curve visualizations.
   - Global feature importance and SHAP summary plots.
6. **📜 Prediction History:**
   - Searchable and filterable SQLite table of all evaluated machinery.
   - CSV export functionality.

---

## 13. Limitations

1. **Statistical Probability vs. Failure Timing:** The ML model outputs a conditional likelihood of failure given sensor parameters; it does not estimate exact time-to-failure in operating hours.
2. **Synthetic AI4I Baseline Assumptions:** The failure rules in the AI4I benchmark represent specific milling machine mechanics and may require calibration for alternative equipment (e.g. pumps, compressors, turbines).
3. **Sensor Noise:** Real-world vibration and ultrasonic spectral telemetry are not present in this dataset.

---

## 14. Future Enhancements

1. **Vibration Spectrum Ingestion:** Integrate accelerometer vibration FFT spectral analysis.
2. **Remaining Useful Life (RUL) Modeling:** Train survival regression or LSTM architectures to predict exact cycles/hours until wear-out.
3. **IoT Edge Integration:** Implement MQTT / OPC-UA connectors to stream live telemetry directly from Siemens and Fanuc CNC controllers into PredictX.
4. **Automated CMMS Work Orders:** Direct integration with enterprise maintenance systems (e.g. SAP PM, IBM Maximo) to automatically dispatch technician work orders upon critical risk detection.

---

## License

This project is licensed under the MIT License — see the LICENSE file for details.
