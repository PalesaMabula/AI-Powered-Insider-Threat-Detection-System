# AI-Powered Insider Threat Detection System

Insider threats are uniquely difficult to detect — unlike external attackers, insiders already have authorised access, making it hard to separate normal behaviour from malicious activity. This system uses machine learning to analyse employee behavioural patterns and classify activity as **Normal** or **Malicious**, with every prediction accompanied by a plain-language explanation of why.

---

## The Problem It Solves

- Traditional rule-based monitoring has false positive rates of 85–99% and can't adapt to new threat patterns
- Insider incidents take an average of 85 days to detect
- Most ML-based detection tools are black boxes — useful for flagging, useless for investigation

This system addresses all three: it detects threats early, reduces missed detections, and explains every decision using SHAP so analysts and managers can act with confidence.

---

## Tech Stack

| Layer | Tools |
|---|---|
| ML Models | Random Forest + XGBoost (soft-voting ensemble) |
| Explainability | SHAP |
| Imbalance Handling | SMOTE |
| Backend | Python, Flask |
| Frontend | HTML, CSS, JavaScript |

---

## Features Analysed

Files burned to removable devices, off-hours printing, building access frequency, unique campus locations, employee position, department, security classification, and seniority.

---

## Getting Started

```bash
pip install -r requirements.txt
python model_training.py
python app.py
```

Visit `http://localhost:5000`
