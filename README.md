# 🔍 AI-Powered Insider Threat Detection System

Most security breaches don't come from outside — they come from within.
This system uses machine learning to detect insider threats in real time,
analysing employee behaviour patterns and flagging anomalies before they
become incidents.

---

## 🧠 How It Works

Every employee leaves a behavioural footprint — files burned to devices,
pages printed after hours, unusual campus access. This system learns what
"normal" looks like, and raises the alarm when something doesn't add up.

Each prediction comes with a full **SHAP explanation** showing exactly
which behaviours drove the risk score — not just *what* the model decided,
but *why*.

---

## ⚙️ Tech Stack

| Layer | Tools |
|---|---|
| ML Models | Random Forest + XGBoost (soft-voting ensemble) |
| Explainability | SHAP (SHapley Additive exPlanations) |
| Imbalance Handling | SMOTE oversampling |
| Backend | Python, Flask |
| Frontend | HTML, CSS, JavaScript |
| Deployment | Docker, Docker Compose |

---

## 🚨 Behavioural Features Analysed

- Files burned to removable devices
- Files burned from external locations
- Total pages printed
- Pages printed outside working hours
- Number of building entries
- Unique campus locations visited
- Employee position, department & classification
- Years of seniority

---

## 🚀 Getting Started

**Install dependencies**
```bash
pip install -r requirements.txt
```

**Train the model**
```bash
python model_training.py
```

**Run the app**
```bash
python app.py
```

Visit `http://localhost:5000`


## 📊 Model Output

Every prediction returns:
- ✅ **NORMAL** or 🚨 **MALICIOUS** classification
- Confidence score
- SHAP feature breakdown showing what drove the decision
