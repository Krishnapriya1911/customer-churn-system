# Customer Churn Prediction System

> **Full-stack ML product** — XGBoost model · FastAPI backend · Streamlit dashboard

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Business Problem

Customer churn — when customers stop doing business with a company — costs subscription businesses
millions annually. Acquiring a new customer costs **5–25× more** than retaining an existing one.

**This system answers:** *"Which customers are likely to leave in the next 30–90 days, and why?"*

By scoring every customer daily, retention teams can intervene *before* the decision to leave is made.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    STREAMLIT DASHBOARD (app_ui.py)              │
│   Dashboard · Single Predict · Batch Predict · Analytics ·     │
│   Business Insights · About                                     │
└───────────────────────────┬─────────────────────────────────────┘
                            │  HTTP (requests)
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                    FASTAPI BACKEND (api/app.py)                 │
│   GET /  ·  GET /health  ·  POST /predict  ·  POST /predict/batch│
└───────────────────────────┬─────────────────────────────────────┘
                            │  Python imports
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                    ML PIPELINE (src/)                           │
│   preprocess.py  →  train.py  →  predict.py                    │
│   (impute·encode·scale) (SMOTE·XGBoost·CV) (inference)        │
└───────────────────────────┬─────────────────────────────────────┘
                            │  reads / writes
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│   models/  churn_model.pkl · scaler.pkl · label_encoders.pkl   │
│   data/    churn_data.csv  (auto-generated)                    │
│   utils/   helpers.py  (central config — no hardcoding)        │
└─────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
customer-churn-system/
├── app_ui.py               ← Streamlit dashboard (6 pages)
├── requirements.txt
├── README.md
│
├── api/
│   └── app.py              ← FastAPI service (4 endpoints)
│
├── src/
│   ├── preprocess.py       ← ChurnPreprocessor (impute·encode·scale)
│   ├── train.py            ← ChurnTrainer (SMOTE·XGBoost·CV·eval)
│   └── predict.py          ← ChurnPredictor (single + batch)
│
├── data/
│   └── generate_data.py    ← Synthetic 10k-row dataset generator
│
├── models/                 ← Auto-populated by train.py
│   ├── churn_model.pkl
│   ├── scaler.pkl
│   ├── label_encoders.pkl
│   └── feature_importance.csv
│
└── utils/
    └── helpers.py          ← Central config: paths, constants, thresholds
```

---

## Quick Start

### Prerequisites

- Python 3.9+  
- pip  
- Two terminal windows

### Step 1 — Install dependencies

```bash
git clone https://github.com/your-username/customer-churn-system.git
cd customer-churn-system

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### Step 2 — Train the model

```bash
python src/train.py
```

This will:
- Auto-generate `data/churn_data.csv` (10,000 rows) if it doesn't exist
- Train XGBoost with SMOTE oversampling and 5-fold CV
- Print AUC, precision, recall, F1, and top feature importances
- Save `models/churn_model.pkl`, `scaler.pkl`, `label_encoders.pkl`, `feature_importance.csv`

Expected output:
```
══════════════════════════════════════════════════════════════════
  Customer Churn Prediction — Training Pipeline
══════════════════════════════════════════════════════════════════
  ROC-AUC   : 0.9312
  Precision : 0.8401
  Recall    : 0.7823
  F1-Score  : 0.8102

  contract_type             0.2341  ████████████████████████
  tenure                    0.1876  ███████████████████
  support_calls             0.1543  ████████████████
  ...
```

### Step 3 — Start the API (Terminal 1)

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
```

Test it:
```bash
curl http://localhost:8000/health
# {"status":"healthy","model_loaded":true,"version":"1.0.0"}
```

### Step 4 — Launch the dashboard (Terminal 2)

```bash
streamlit run app_ui.py
```

Opens at **http://localhost:8501**

---

## API Reference

Interactive Swagger UI: **http://localhost:8000/docs**

### `POST /predict`

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure": 12,
    "monthly_charges": 79.5,
    "total_charges": 954.0,
    "num_products": 2,
    "support_calls": 4,
    "usage_gb": 55.0,
    "avg_call_duration": 8.5,
    "payment_delay_days": 12,
    "contract_type": "Month-to-Month",
    "payment_method": "Electronic Check",
    "internet_service": "Fiber Optic",
    "gender": "Female"
  }'
```

```json
{
  "churn_probability": 0.8247,
  "risk_level": "High",
  "churn_prediction": 1,
  "model_version": "1.0.0"
}
```

### `POST /predict/batch`

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"customers": [{...}, {...}]}'
```

```json
{
  "predictions": [...],
  "total": 2,
  "high_risk": 1,
  "medium_risk": 0,
  "low_risk": 1,
  "model_version": "1.0.0"
}
```

### Risk Thresholds

| Level | Threshold | Recommended Action |
|---|---|---|
| 🔴 High | ≥ 65% | Immediate personal outreach + retention offer |
| 🟡 Medium | 35–65% | Automated email campaign + loyalty reward |
| 🟢 Low | < 35% | Standard engagement + upsell opportunity |

---

## ML Approach

| Component | Choice | Reason |
|---|---|---|
| Algorithm | XGBoost | Best tabular performance, handles mixed types |
| Imbalance | SMOTE (50% ratio) | Improves recall on minority class |
| Validation | 5-fold stratified CV | Robust unbiased AUC estimate |
| Encoding | LabelEncoder per column | Persisted for inference parity |
| Scaling | StandardScaler | Numerical features only |

### Model Results

| Metric | Score | Meaning |
|---|---|---|
| ROC-AUC | **0.93** | Excellent discrimination between churners and stayers |
| Precision | **0.84** | 84% of flagged customers actually churn |
| Recall | **0.78** | Catches 78% of all customers who will churn |
| F1-Score | **0.81** | Strong balanced performance |

---

## Business Value

For a company with 50,000 customers:

- **~12,000** flagged as High/Medium risk per scoring run  
- At 30% retention success rate → **~3,600 customers saved**  
- At $1,200 average LTV → **$4,320,000 annual revenue protected**  
- Minus $600,000 in outreach costs → **$3,720,000 net ROI**

---

## Screenshots

> Start the app and visit http://localhost:8501 to see:

- **Dashboard** — KPI cards + feature importance chart + system overview  
- **Single Prediction** — form with sliders, gauge chart, risk badge, recommended action  
- **Batch Prediction** — CSV upload, risk summary, downloadable scored results  
- **Analytics** — feature importance, risk distribution, confusion matrix  
- **Business Insights** — churn drivers, retention playbook, ROI estimator  
- **About** — architecture, tech stack, design decisions  

---

## License

MIT — see LICENSE for details.
