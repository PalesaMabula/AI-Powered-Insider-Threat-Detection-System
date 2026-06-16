import os
import warnings
import joblib
import numpy as np
import shap

from flask import Flask, jsonify, render_template

warnings.filterwarnings("ignore")

app = Flask(__name__)

MODEL_PATH = "model.pkl"

FEATURES = [
    "total_files_burned","burned_from_other","total_printed_pages","num_printed_pages_off_hours","num_entries","num_unique_campus","employee_position","employee_department","employee_seniority_years","employee_classification",
]

FEATURE_LABELS = {
    "total_files_burned"         : "Files burned to device","burned_from_other"    : "Files burned from other locations","total_printed_pages" : "Total pages printed","num_printed_pages_off_hours": "Pages printed off hours","num_entries"                : "Number of entries","num_unique_campus"          : "Unique campus visits",
    "employee_position"          : "Employee position","employee_department"        : "Employee department","employee_seniority_years"   : "Seniority years","employee_classification"    : "Employee classification",
}

#get the average for feature claculation in UI 
KNOWN_AVERAGES = {
    "total_files_burned"         : 9,
    "burned_from_other"          : 2,
    "total_printed_pages"        : 14,
    "num_printed_pages_off_hours": 1,
    "num_entries"                : 3,
    "num_unique_campus"          : 1,
    "employee_seniority_years"   : 12,
}


system_data = {}


#model 

def load_or_train():
    if not os.path.exists(MODEL_PATH):
        print("model.pkl not found — run model_training.py first")
        exit()

    print("Loading saved model...")
    saved = joblib.load(MODEL_PATH)
    system_data["model"]         = saved["model"]
    rf_estimator = saved["model"].named_estimators_["random_forest"]
    system_data["explainer"] = shap.TreeExplainer(rf_estimator)
    system_data["X_test"]        = saved["X_test"]
    system_data["y_test"]        = saved["y_test"]
    system_data["feature_means"] = saved["feature_means"]
    print("System ready.")



def get_shap_values(employee):
    shap_values = system_data["explainer"].shap_values(employee)
    if isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        return shap_values[0, :, 1]
    return np.array(shap_values[1])[0]


#summary that will show in the Ui 
def build_summary(prediction, confidence, employee, sorted_shap):
    if prediction == 1:
        files_burned = int(employee["total_files_burned"].values[0])
        avg_files    = KNOWN_AVERAGES["total_files_burned"]

        if files_burned > avg_files:
            return (
                f"This employee has been flagged as a "
                f"<strong>potential insider threat</strong> with {confidence:.0f}% confidence. "
                f"The primary concern is an unusually high number of files transferred "
                f"to external storage ({files_burned} files compared to an average of {avg_files}). "
                f"An immediate review is recommended."
            )
        else:
            top_label = FEATURE_LABELS.get(sorted_shap[0][0], sorted_shap[0][0])
            return (
                f"This employee has been flagged as a "
                f"<strong>potential insider threat</strong> with {confidence:.0f}% confidence. "
                f"The model identified a high-risk combination of behavioural patterns — "
                f"particularly <strong>{top_label}</strong> — that strongly correlates "
                f"with insider threat activity. An immediate review is recommended."
            )
    return (
        f"This employee is <strong>behaving normally</strong> with {confidence:.0f}% confidence. "
        f"Their file transfers, printing activity, and building access are all within the "
        f"expected range for someone in their role. No further action is required at this time."
    )


# risck indicator 

def build_risk_indicators(employee, prediction, sorted_shap):

    indicators   = []

    files_burned = float(employee["total_files_burned"].values[0])
    off_hours    = float(employee["num_printed_pages_off_hours"].values[0])
    entries      = float(employee["num_entries"].values[0])
    burned_other = float(employee["burned_from_other"].values[0])
    printed      = float(employee["total_printed_pages"].values[0])

    if prediction == 1:

        # raw behavioural checks
        if files_burned > KNOWN_AVERAGES["total_files_burned"]:
            indicators.append({"severity": "high", "icon": "ti-flame",
                "message": (
                    f"Burned <strong>{int(files_burned)} files</strong> to an external device. "
                    f"The average employee transfers only {KNOWN_AVERAGES['total_files_burned']} files. "
                    f"This is the strongest indicator of data theft."
                )})

        if off_hours > KNOWN_AVERAGES["num_printed_pages_off_hours"]:
            indicators.append({"severity": "medium", "icon": "ti-printer",
                "message": (
                    f"Printed <strong>{int(off_hours)} pages outside of working hours</strong>. "
                    f"Printing after hours with no clear justification is a recognised warning sign."
                )})

        if entries > 5:
            indicators.append({"severity": "medium", "icon": "ti-clock",
                "message": (
                    f"Accessed the building <strong>{int(entries)} times in one day</strong>. "
                    f"The normal average is {KNOWN_AVERAGES['num_entries']} entries."
                )})

        if burned_other > KNOWN_AVERAGES["burned_from_other"]:
            indicators.append({"severity": "medium", "icon": "ti-database-export",
                "message": (
                    f"Transferred <strong>{int(burned_other)} files from non-standard locations</strong>. "
                    f"This suggests data was sourced from unusual areas before removal."
                )})

        if printed > KNOWN_AVERAGES["total_printed_pages"] and len(indicators) < 3:
            indicators.append({"severity": "medium", "icon": "ti-file",
                "message": (
                    f"Printed <strong>{int(printed)} pages</strong> in total — "
                    f"well above the average of {KNOWN_AVERAGES['total_printed_pages']} pages."
                )})

        # fSHAP contributions
        
        shown_labels = set(FEATURE_LABELS.get(f, f)
                           for f in ["total_files_burned", "burned_from_other",
                                     "total_printed_pages", "num_printed_pages_off_hours",
                                     "num_entries"]
                           if float(employee[f].values[0]) >
                              KNOWN_AVERAGES.get(f, 0))

        for feature, value in sorted_shap:
            if len(indicators) >= 4:
                break
            if value <= 0:
                continue
            label = FEATURE_LABELS.get(feature, feature)
            if label in shown_labels:
                continue
            raw = float(employee[feature].values[0])
            avg = KNOWN_AVERAGES.get(feature, 0)
            indicators.append({"severity": "medium", "icon": "ti-alert-triangle",
                "message": (
                    f"<strong>{label}</strong> was identified as a risk factor "
                    f"by the model (employee value: {raw:.0f}, dataset average: {avg}). "
                    f"This behavioural pattern contributes to the overall risk score."
                )})
            shown_labels.add(label)

    else:
        indicators.append({"severity": "low", "icon": "ti-check",
            "message": (
                f"Only <strong>{int(files_burned)} files</strong> transferred to external media — "
                f"well within the normal range (average: {KNOWN_AVERAGES['total_files_burned']})."
            )})
        indicators.append({"severity": "low", "icon": "ti-check",
            "message": (
                f"After-hours printing: <strong>{int(off_hours)} pages</strong> — "
                f"no unusual activity detected."
            )})
        indicators.append({"severity": "low", "icon": "ti-check",
            "message": (
                f"Building access: <strong>{int(entries)} entries</strong> — "
                f"consistent with a normal working pattern."
            )})
        indicators.append({"severity": "low", "icon": "ti-check",
            "message": (
                f"Total pages printed: <strong>{int(printed)}</strong> — "
                f"within the expected range (average: {KNOWN_AVERAGES['total_printed_pages']})."
            )})

    if not indicators:
        indicators.append({"severity": "low", "icon": "ti-check",
            "message": "No unusual activity detected. All behaviour is within normal range."})

    return indicators[:4]


#home page
@app.route("/")
def index():
    X_test  = system_data["X_test"]
    y_test  = system_data["y_test"]
    indices = [
        {"index": i, "label": "Malicious" if y_test.iloc[i] == 1 else "Normal"}
        for i in X_test.index.tolist()
    ]
    return render_template("index.html", indices=indices)



#rounting , analyze employee 


@app.route("/api/analyse/<int:index>")
def analyse(index):

    x_test = system_data["X_test"]
    y_test = system_data["y_test"]

    if index < 0 or index >= len(x_test):
        return jsonify({"error": "Index out of range"}), 400

    employee   = x_test.iloc[[index]]
    actual     = int(y_test.iloc[index])

    prediction = int(system_data["model"].predict(employee)[0])
    proba      = system_data["model"].predict_proba(employee)[0]
    confidence = float(proba[1] if prediction == 1 else proba[0]) * 100
    risk_score = int(round(float(proba[1]) * 100))

    
    shap_array  = get_shap_values(employee)
    sorted_shap = sorted(zip(FEATURES, shap_array.tolist()),
                         key=lambda x: abs(x[1]), reverse=True)
    max_abs = max(abs(value) for _, value in sorted_shap) or 1

    
    contributions = []
    for feature, value in sorted_shap:
        contributions.append({
            "feature"  : FEATURE_LABELS.get(feature, feature),
            "value"    : round(float(value), 4),
            "pct"      : int(round(abs(value) / max_abs * 100)),
            "direction": "risk" if value > 0 else "safe",
        })

    # risk score breakdown
    breakdown = []
    for feature, value in sorted_shap:
        breakdown.append({
            "label"    : FEATURE_LABELS.get(feature, feature),
            "score"    : int(round(abs(value) / max_abs * 100)),
            "direction": "risk" if value > 0 else "safe",
        })

    if prediction == 1 and actual == 1:
        outcome = "true_positive"
    elif prediction == 0 and actual == 0:
        outcome = "true_negative"
    elif prediction == 0 and actual == 1:
        outcome = "false_negative"
    elif prediction == 1 and actual == 0:
        outcome = "false_positive"
    else:
        outcome = "unknown"

    return jsonify({
        "label"          : "Malicious" if prediction == 1 else "Normal",
        "confidence"     : round(confidence, 1),
        "risk_score"     : risk_score,
        "actual"         : actual,
        "outcome"        : outcome,
        "summary"        : build_summary(prediction, confidence, employee, sorted_shap),
        "risk_indicators": build_risk_indicators(employee, prediction, sorted_shap),
        "contributions"  : contributions,
        "breakdown"      : breakdown,
    })


#this shows which indexes are malicious 

@app.route("/demo-indices")
def demo_indices():
    y_test = system_data["y_test"]
    X_test = system_data["X_test"]
    malicious = X_test[y_test == 1].index.tolist()
    normal    = X_test[y_test == 0].index.tolist()
    return jsonify({
        "malicious_indices": malicious[:20],
        "normal_indices"   : normal[:20],
        "total_malicious"  : len(malicious),
        "total_normal"     : len(normal),
    })

#port500 is where the app runs 
if __name__ == "__main__":
    load_or_train()
    app.run(debug=False, port=5000)